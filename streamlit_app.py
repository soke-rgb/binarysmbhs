"""
Binary vs. single SMBH lightcurve classifier demo (Streamlit).
Pipeline: sliders -> lightcurve generation -> preprocessing -> CNN inference -> class probabilities.
Search for "PLUG IN" to find the three places you need to edit.
"""
import glob

import jax
import matplotlib
import numpy as np
import streamlit as st
import torch
from tinygp import GaussianProcess, kernels
from sims_for_transformer import PeriodicMean

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Settings (match these to how your network was trained!)
# ----------------------------------------------------------------------------
N_POINTS = 915          # number of time samples fed to the CNN
T_MAX = 3650.0           # total duration of the lightcurve (same units as period/tau)
CLASS_NAMES = ["Binary SMBH (periodic + stochastic)","Single SMBH (stochastic only)"]
# ^ order must match your network's output indices (index 0, index 1)

T = np.linspace(0.0, T_MAX, N_POINTS)

# ----------------------------------------------------------------------------
# PLUG IN #1: your periodic lightcurve function
# Must return an array the same length as t, centered around 1 (it gets multiplied
# with the stochastic lightcurve). Add/rename parameters as needed, and make
# matching sliders in the sidebar below.
# ----------------------------------------------------------------------------
def periodic_lightcurve(t, period, amplitude, phase):
    return 1.0 + amplitude * np.sin(2 * np.pi * t / period + phase)  # placeholder, replace me


# ----------------------------------------------------------------------------
# Stochastic part: damped random walk with tinygp
# ----------------------------------------------------------------------------
def stochastic_lightcurve(t, sigma, tau, seed):
    kernel = kernels.quasisep.Exp(scale=tau, sigma=sigma**2)
    gp = GaussianProcess(kernel, t, diag=1e-8)
    drw = np.asarray(gp.sample(jax.random.PRNGKey(int(seed))))
    # drw -= np.mean(drw)
    return drw


@st.cache_data
def make_lightcurve(is_periodic, Mtot, q, P, inc, ecc, fs, pomega, alphanu, sigma, tau, seed):
    stoch = stochastic_lightcurve(T, sigma, tau, seed)
    if is_periodic:
        pmean_obj = PeriodicMean(Mtot=Mtot, q = q, P = P, inc = inc, ecc = ecc, fs = fs, pomega = pomega, alphanu = alphanu)
        per = pmean_obj(T * 86400)
    else:
        per = np.ones_like(T)  # periodic switched off
    per = -2.5 * np.log10(per)

    print('per shape: ')
    print(per.shape)
    print(per)
    print()
    return stoch + per, per


# ----------------------------------------------------------------------------
# PLUG IN #2: preprocessing, identical to what you did before training
# ----------------------------------------------------------------------------
def preprocess(y):
    y = (y - y.mean()) / max(y.std(), 1e-20)  # placeholder, replace me
    return y.astype(np.float32)


# ----------------------------------------------------------------------------
# Model loading (cached so each file loads only once)
# ----------------------------------------------------------------------------
MODEL_FILES = sorted(glob.glob("*.pt") + glob.glob("models/*.pt"))


# @st.cache_resource
# def load_model(path):
#     from model import cnn1d  # <- your file and class name

#     obj = torch.load(path, map_location="cpu", weights_only=False)
#     # Some training scripts save {"model_state_dict": ..., "epoch": ...} instead of bare weights
#     state = obj["model_state_dict"] if "model_state_dict" in obj else obj

#     net = cnn1d()  # <- same constructor arguments as in training
#     net.load_state_dict(state)
#     return net.eval()
from model import cnn1d, cnn2d  # <- your two class names

# One entry per .pt file: which class builds it, and with what arguments
MODEL_REGISTRY = {
    "model_a.pt": (cnn1d, {}),                 # <- e.g. {"n_filters": 32}
    "model_b.pt": (cnn2d, {"dropout": 0.3}),   # <- whatever you used in training
}


@st.cache_resource
def load_model(path):
    key = path.split("/")[-1]  # works for "model_a.pt" and "models/model_a.pt"
    if key not in MODEL_REGISTRY:
        raise ValueError(f"{key} is not in MODEL_REGISTRY")
    cls, kwargs = MODEL_REGISTRY[key]

    obj = torch.load(path, map_location="cpu", weights_only=False)
    state = obj["model_state_dict"] if "model_state_dict" in obj else obj

    net = cls(**kwargs)
    net.load_state_dict(state)
    return net.eval()

###

def run_model(model_name, y):
    x = torch.from_numpy(preprocess(y)).reshape(1, 1, -1)  # (batch, channel, time)
    with torch.no_grad():
        out = load_model(model_name)(x).flatten()
    if out.numel() == 1:  # single sigmoid output = P(binary)
        p1 = torch.sigmoid(out)[0].item()
        return [1 - p1, p1]
    return torch.softmax(out, dim=0).tolist()  # two logits


# ----------------------------------------------------------------------------
# UI: sidebar (left) = controls, main area (right) = plot
# ----------------------------------------------------------------------------
st.set_page_config(page_title="SMBH Lightcurve Classifier", layout="wide")
st.title("Binary vs. Single SMBH Lightcurve Classifier")

with st.sidebar:
    st.header("Parameters")
    is_periodic = st.checkbox("Periodic signal (binary)", value=True)
    # PLUG IN: add sliders here for your periodic function's parameters
    log10_Mtot = st.slider("log10(Total Binary Mass)", 7, 11, 9, step=0.01)
    Mtot = 10**log10_Mtot
    q = st.slider("Mass ratio", 0.05, 1, 0.5, step=0.05)
    P = st.slider("Orbital Period", 30, 3500, 30, step=35)
    inc = st.slider("Inclination angle", 0, np.pi / 2. - 0.01, np.radians(83.), step=0.01)
    ecc = st.slider("Eccentricity", 0, 0.99, 0.2, step=.05)
    fs = st.slider("Fraction of secondary light", 0, 1, 0.75, step=.01)
    pomega = st.slider("Argument of pericenter", 0, 2 * np.pi, 0, step=.1)
    alphanu = st.slider("Spectral index", -2., 0, -0.4, step=.1)
    
    sigma = st.slider("Sigma (DRW amplitude)", 0.01, 0.4, 0.2, step=0.01)
    tau = st.slider("Tau (DRW timescale)", 30, 3500, 30, 1)
    
    seed = st.number_input("Random seed", value=0, step=1)

    if MODEL_FILES:
        model_name = st.selectbox("Model", MODEL_FILES)
    else:
        model_name = None
        st.warning("No .pt model found. Put your model file(s) next to streamlit_app.py.")

    predict_clicked = st.button("Predict", type="primary", disabled=model_name is None)

params = (is_periodic, Mtot, q, P, inc, ecc, fs, pomega, alphanu, sigma, tau, int(seed))
y, per = make_lightcurve(*params)

print(y.shape)

# Right side: lightcurve plot
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.scatter(T, y, s=3, color='black')
ax.plot(T, per, lw=0.75, color=(0, .4, 1, .75))

ax.set_xlabel("Time")
ax.set_ylabel("Magnitudes")
ax.invert_yaxis()
ax.set_title("Simulated lightcurve!")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

# Prediction: classify exactly the lightcurve on screen, and remember the result
if predict_clicked:
    st.session_state["result"] = (params, model_name, run_model(model_name, y))

with st.sidebar:
    st.header("Prediction")
    if "result" in st.session_state:
        used_params, used_model, probs = st.session_state["result"]
        for name, p in zip(CLASS_NAMES, probs):
            st.write(name)
            st.progress(float(p), text=f"{p:.1%}")
        if (used_params, used_model) != (params, model_name):
            st.caption("Parameters changed since this prediction. Press Predict to update.")
    else:
        st.caption("Press Predict to classify the lightcurve.")
