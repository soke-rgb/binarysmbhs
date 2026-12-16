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
from models import cnn1d, cnn2d, IrregularStem

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Settings (match these to how your network was trained!)
# ----------------------------------------------------------------------------

def generate_time_arr(n_pts, t_max=3650.):
    t = np.linspace(0.0, t_max, n_pts)
    return t

# N_POINTS = 915          # number of time samples fed to the CNN # Doesn't necessarily need to be 915!
# T_MAX = 3650.0           # total duration of the lightcurve

CLASS_NAMES = ['Single SMBH (noise only)', 'Binary SMBH (periodic signal + noise)']

# ----------------------------------------------------------------------------
# PLUG IN #1: your periodic lightcurve function - 12/15: Replaced this with my periodic mean function!

# ----------------------------------------------------------------------------
# Stochastic part: damped random walk with tinygp
# ----------------------------------------------------------------------------
def stochastic_lightcurve(t, sigma, tau, seed):
    kernel = kernels.quasisep.Exp(scale=tau, sigma=sigma**2)
    gp = GaussianProcess(kernel, t, diag=1e-8)
    drw = np.asarray(gp.sample(jax.random.PRNGKey(int(seed))))
    drw = drw - np.mean(drw) # zero the DRW!
    return drw


@st.cache_data
def make_lightcurve(is_periodic, Mtot, q, P, inc, ecc, fs, pomega, alphanu, sigma, tau, seed, t):
    stoch = stochastic_lightcurve(t, sigma, tau, seed)
    if is_periodic:
        pmean_obj = PeriodicMean(Mtot=Mtot, q = q, P = P, inc = inc, ecc = ecc, fs = fs, pomega = pomega, alphanu = alphanu)
        per = pmean_obj(t * 86400)
    else:
        per = np.ones_like(t)  # periodic switched off
    per = -2.5 * np.log10(per)
    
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
MODEL_FILES = glob.glob("models/*.pt")

# @st.cache_resource
# def load_model(path):
#     from model import cnn1d  # <- your file and class name

#     obj = torch.load(path, map_location="cpu", weights_only=False)
#     # Some training scripts save {"model_state_dict": ..., "epoch": ...} instead of bare weights
#     state = obj["model_state_dict"] if "model_state_dict" in obj else obj

#     net = cnn1d()  # <- same constructor arguments as in training
#     net.load_state_dict(state)
#     return net.eval()

# Which class builds which .pt file, and what kind of input it takes.
MODEL_REGISTRY = {
    "ts_cnn.pt": (cnn1d, "Time-series CNN"),
    "spec_cnn.pt": (cnn2d, "Spec-based CNN"),
    "ts_transformer.pt": (IrregularStem, "Time-series Transformer"),    
}

@st.cache_resource
def load_model(path):
    key = path.split("/")[-1] # Grabs file name at the end of "path" string
    
    if key not in MODEL_REGISTRY:
        raise ValueError(f"{key} is not in MODEL_REGISTRY (edit the keys in streamlit_app.py)")

    cls, _ = MODEL_REGISTRY[key]# Grabs model class (cls) from the registry
    obj = torch.load(path, map_location="cpu", weights_only=False) # Loads the .pt model file (model state dictionary)
    state = obj["model_state_dict"] if "model_state_dict" in obj else obj # Double checks that the object is a model state dictionary
    net = cls() # Calls the class
    net.load_state_dict(state) # Stitches the loaded state dictionary (obj['model_state_dict']) to the class
    
    return net.eval() # Gets the model ready to be applied to a new input tensor

###

def run_model(model_name, y):
    x = torch.from_numpy(preprocess(y)).reshape(1, 1, -1) # (batch size, channel, time)
    # print('y check: ')
    # print(y)
    # print()

    # print('preprocessed y check: ')
    # print(preprocess(y))
    # print()

    # print('y check: ')
    # print()
    
    with torch.no_grad(): # I think this just lets torch know we don't need to save gradients for backprop, 
        # we're just using the model for evaluation
        out = load_model(model_name)(x).flatten()

    # print('out check: ')
    # print(out)
    # print()
    return torch.softmax(out, dim=0).tolist() # Softmaxes the model outputs to perform model selection


# ----------------------------------------------------------------------------
# UI: sidebar (left) = controls, main area (right) = plot
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Light Curve Classifier", layout="wide")
st.title("Binary vs. Single SMBH Light Curve Classifier")

with st.sidebar:
    st.header("Parameters")
    is_periodic = st.checkbox("Periodic signal (binary)", value=True)
    
    log10_Mtot = st.slider("log10(Total Binary Mass)", 7, 11, 9, step=0.01, disabled=not is_periodic)
    Mtot = 10**log10_Mtot
    q = st.slider("Mass ratio", 0.05, 1, value=0.5, step=0.05, disabled=not is_periodic)
    P = st.slider("Orbital Period", 150, 3500, value=1000, step=50, disabled=not is_periodic)
    inc = st.slider("Inclination angle", 0, np.pi / 2. - 0.01, value=np.radians(80.), step=0.01, disabled=not is_periodic)
    ecc = st.slider("Eccentricity", 0, 0.99, value=0.2, step=.01, disabled=not is_periodic)
    fs = st.slider("Fraction of secondary light", 0, 1, value=0.75, step=.01, disabled=not is_periodic)
    pomega = st.slider("Argument of pericenter", 0, 2 * np.pi, value=0, step=.05, disabled=not is_periodic)
    alphanu = st.slider("Spectral index", -2., 1., value=-0.4, step=.05, disabled=not is_periodic)

    sigma = st.slider("Sigma (noise amplitude)", 0.01, 0.4, value=0.2, step=0.01)
    tau = st.slider("Tau (noise timescale)", 105, 3500, value=500, step=50)

    n_pts = st.slider('Number of Observations', 50, 1000, value=910, step=10)
    
    seed = st.number_input("Random seed", value=0, step=1)

    if MODEL_FILES:
        model_name = st.selectbox("Model", MODEL_FILES)
    else:
        model_name = None
        st.warning("No .pt model found. Put your model file(s) next to streamlit_app.py.")

    predict_clicked = st.button("Predict", type="primary", disabled=model_name is None)

t = generate_time_arr(n_pts=n_pts)
params = (is_periodic, Mtot, q, P, inc, ecc, fs, pomega, alphanu, sigma, tau, int(seed))
y, per = make_lightcurve(*params, t=t)

# Right side: lightcurve plot
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.scatter(t, y, s=3, color='black')
ax.plot(t, per, lw=0.75, color=(0, .4, 1, .75))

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
