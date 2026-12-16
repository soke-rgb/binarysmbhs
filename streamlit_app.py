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
from scipy.signal import ShortTimeFFT
from scipy.signal.windows import hann
from sims_for_transformer import PeriodicMean
from models import cnn1d, cnn2d, IrregularStem

matplotlib.use("Agg")
import matplotlib.pyplot as plt
CADENCE_DAYS = 4.0       # one observation every 4 days
FS = 1.0 / CADENCE_DAYS 
CLASS_NAMES = ['Single SMBH (noise only)', 'Binary SMBH (periodic signal + noise)']

# ----------------------------------------------------------------------------
# Building light curve
# ----------------------------------------------------------------------------
# Latent light curve used for simulations
t_latent = np.arange(0, 3650, 1)

def stochastic_lightcurve(t, sigma, tau, seed):
    kernel = kernels.quasisep.Exp(scale=tau, sigma=sigma**2)
    gp = GaussianProcess(kernel, t, diag=1e-8)
    drw = np.asarray(gp.sample(jax.random.PRNGKey(int(seed))))
    drw = drw - np.mean(drw) # zero the DRW!
    return drw

@st.cache_data
def make_lightcurve(is_periodic, Mtot, q, P, inc, ecc, fs, pomega, alphanu, sigma, tau, seed, cadence, t_latent):
    '''
    Uses binary + noise parameters to generate a realistic SMBHB light curve

    Parameters:
    ----------
    `is_periodic`: Boolean which controls whether a light curve is periodic.
    
    `Mtot`: Total mass [M_sun]
    `q`: Mass ratio
    `P`: Orbital period [days]
    `inc`: Inclination angle [rad] (pi/2 is edge-on)
    `ecc`: Orbital eccentricity
    `fs`: Fraction of secondary light
    `pomega`: Argument of pericenter [rad] (Phase at which orbit reaches periapsis)
    
    `sigma`: Damped Random Walk (noise) amplitude
    `tau`: Damped Random Walk (noise) timescale [days]

    `cadence`: Observation cadence for time array used to generated OBSERVED light curve
    `t_latent`: Time array used to generate LATENT light curve (downsampled)
    '''
    
    stoch = stochastic_lightcurve(t_latent, sigma, tau, seed)
    if is_periodic:
        pmean_obj = PeriodicMean(Mtot=Mtot, q = q, P = P, inc = inc, ecc = ecc, fs = fs, pomega = pomega, alphanu = alphanu)
        per, primary_positions, secondary_positions = pmean_obj(t_latent * 86400) # Grab periodic signal, and orbital positions!
    else:
        per = np.ones_like(t_latent)  # periodic switched off
        primary_positions = secondary_positions = np.zeros((3, t_latent.shape[0]))
    per = -2.5 * np.log10(per)

    t_obs = t_latent[::int(cadence)]
    y_obs = (stoch + per)[::int(cadence)]
    
    return t_obs, y_obs, per, primary_positions, secondary_positions

# ----------------------------------------------------------------------------
# Preprocessing step - identical to that used before training model
# ----------------------------------------------------------------------------
# def preprocess(y):
#     y = (y - y.mean()) / max(y.std(), 1e-20)  # placeholder, replace me
#     return y.astype(np.float32)

# % new preprocessing steps 
MEAN_1D, STD_1D = -0.002027751562816506, 0.22246651362234832   # <- replace
MEAN_2D, STD_2D = -36.485979017817314, 17.860386100627238   # <- replace
def preprocess_1d(y):
    return ((y - MEAN_1D) / max(STD_1D, 1e-30)).astype(np.float32)


def get_sft(n, fs=FS):
    return ShortTimeFFT(hann(n // 2), hop=16, fs=fs, scale_to="psd")

def spec_data(lc, fs=FS):
    Sx = get_sft(len(lc), fs).spectrogram(lc)
    return 10 * np.log10(np.maximum(Sx, 1e-12))  # shape (229, 86) for 915 points

def preprocess_2d(y):
    spec = spec_data(y)
    return ((spec - MEAN_2D) / max(STD_2D, 1e-30)).astype(np.float32)

# ----------------------------------------------------------------------------
# Model loading (cached so each file loads only once)
# ----------------------------------------------------------------------------
MODEL_FILES = glob.glob("models/*.pt")

MODEL_REGISTRY = {  # file name -> (model class, input type)
    "ts_cnn.pt": (cnn1d, "1d"),
    "spec_cnn.pt": (cnn2d, "2d"),
    "ts_transformer.pt": (IrregularStem, "irregular"),
}

MODEL_LABELS = {  # friendly names shown in the dropdown
    "ts_cnn.pt": "Time-series CNN",
    "spec_cnn.pt": "Spec-based CNN",
    "ts_transformer.pt": "Time-series Transformer",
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
# def run_model(model_name, y):
#     kind = MODEL_REGISTRY[model_name.split("/")[-1]][1]
#     if kind == "1d":
#         x = torch.from_numpy(preprocess_1d(y)).reshape(1, 1, -1)       # (batch, channel, time)
#     else:
#         x = torch.from_numpy(preprocess_2d(y)).reshape(1, 1, 229, 86)  # (batch, channel, freq, time)
#     with torch.no_grad():
#         out = load_model(model_name)(x).flatten()
#     return torch.softmax(out, dim=0).tolist()  # both networks output two logits
def run_model(model_name, y):
    kind = MODEL_REGISTRY[model_name.split("/")[-1]][1]
    if kind == "1d":
        x = torch.from_numpy(preprocess_1d(y)).reshape(1, 1, -1)  # (batch, channel, time)
    elif kind == "2d":
        spec = preprocess_2d(y)
        if spec.shape != (229, 86):
            st.error(f"The spectrogram CNN was trained on 229 x 86 spectrograms (4-day cadence), "
                     f"but this lightcurve gives {spec.shape}. Set the cadence slider to 4.")
            st.stop()
        x = torch.from_numpy(spec).reshape(1, 1, 229, 86)  # (batch, channel, freq, time)
    else:
        st.error("This model isn't hooked up to the app yet.")
        st.stop()
    with torch.no_grad():
        out = load_model(model_name)(x).flatten()
    return torch.softmax(out, dim=0).tolist()

def spectrogram_figure(y, period=None):
    SFT = get_sft(len(y))
    Sx_db = spec_data(y)

	fig = plt.figure(figsize=(11, 9))

	subfigs = fig.subfigures(2, height_ratios=[0.8, 1], hspace=0.15)
	# CALL IT ax_spec INSTEAD OF ax_lc
    ax_spec = subfigs[0].subplots()
    axs_orbit = subfigs[1].subplots(1, 2, gridspec_kw={'wspace': 0.25, }, )

    ax_spec.scatter(t, y, s=3, color='black', label='Observed Light Curve')
	
	im = ax_spec.imshow(Sx_db[1:, :], cmap="plasma", origin="lower", aspect="auto",
                   extent=SFT.extent(len(y)))
    ax_spec.set_ylim(0, FS / 2)
    ax_spec.set_xlabel("Time (days)")
    ax_spec.set_ylabel("Frequency (cycles / day)")
    ax_spec.set_title("Spectrogram (input to the 2D CNN)")
	fig.colorbar(im, ax=ax_spec, label="log Power Spectral Density")

	if period:  # red dashed line where the injected period should show up
        ax_spec.axhline(1.0 / period, color="red", lw=1, ls="--")

    # Orbit plots
    axs_orbit[0].scatter(0, 0, marker='x', lw=2, color=(0, 0, 0, 0.25))
    axs_orbit[0].plot(primy, primx, lw=1, color=(0.8, 0, 0))
    axs_orbit[0].plot(secy, secx, lw=1, c=(0, .4, 1))

    axs_orbit[1].scatter(0, 0, marker='x', lw=2, color=(0, 0, 0, 0.25))
    axs_orbit[1].plot(primy, primz, lw=0.5, c=(0.8, 0, 0), label='Primary')
    axs_orbit[1].plot(secy, secz, lw=0.5, c=(0, .4, 1), label='Secondary')

    # This part just ensures the orbit axes are always square and have the correct aspect ratio, so it's obvious when an orbit is eccentric
    xmax = max(np.abs(axs_orbit[0].get_xlim()))
    ymax = max(np.abs(axs_orbit[0].get_ylim()))
    maxlim = max(xmax, ymax)
    axs_orbit[0].set_xlim(-maxlim, maxlim)
    axs_orbit[0].set_ylim(-maxlim, maxlim)

    xmax = max(np.abs(axs_orbit[1].get_xlim()))
    ymax = max(np.abs(axs_orbit[1].get_ylim()))
    maxlim = max(xmax, ymax)
    axs_orbit[1].set_xlim(-maxlim, maxlim)
    axs_orbit[1].set_ylim(-maxlim, maxlim)

    axs_orbit[0].set_title("Edge-on (observer's) view")
	axs_orbit[1].set_title("Top-down view")

    return fig





# ----------------------------------------------------------------------------
# UI: sidebar (left) = controls, main area (right) = plot
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Light Curve Classifier", layout="wide")
st.title("Binary vs. Single SMBH Light Curve Classifier")

with st.sidebar:
    st.header("Parameters")
    with st.container(key="stoch"):
        sigma = st.slider("Sigma (noise amplitude)", 0.01, 0.4, value=0.2, step=0.01,
                         help="Overall amplitude of the random variability. Larger sigma means bigger stochastic swings.")
        tau = st.slider("Tau (noise timescale)", 105, 3500, value=500, step=50,
                        help="Characteristic timescale of the damped random walk. Smaller tau gives rapid wiggles, and larger tau gives slow drifts.")
        seed = st.number_input("Random seed", value=0, step=1, help = "Seed for generating random stochastic noise")

    st.divider()
    is_periodic = st.checkbox("Periodic signal (binary)", value=True)

    log10_Mtot = st.slider("log10(Total Binary Mass)", 7, 11, 9, step=0.01, disabled=not is_periodic,
                        help="[M_sun]")
    Mtot = 10**log10_Mtot
    q = st.slider("Mass ratio", 0.05, 1, value=0.5, step=0.05, disabled=not is_periodic,help="q: Ratio of masses of the two black holes (q=1 means equal mass)" )
    P = st.slider("Orbital Period", 150, 3500, value=1000, step=50, disabled=not is_periodic,help= "[days]")
    inc = st.slider("Inclination angle", 0, np.pi / 2. - 0.01, value=np.radians(80.), step=0.01, disabled=not is_periodic,help="Tilt of orbital plane as seen by an obsever [rad] (pi/2 is edge-on)")
    ecc = st.slider("Eccentricity", 0, 0.99, value=0.2, step=.01, disabled=not is_periodic,help="Elongation/eccentricity of orbit (0 is circular)")
    fs = st.slider("Fraction of secondary light", 0, 1, value=0.75, step=.01, disabled=not is_periodic,help="Fraction of light contributed by secondary (smaller) black hole")
    pomega = st.slider("Argument of pericenter", 0, 2 * np.pi, value=0, step=.05, disabled=not is_periodic,help="Phase at which orbit reaches periapsis [radians]")
    alphanu = st.slider("Spectral index", -2., 1., value=-0.4, step=.05, disabled=not is_periodic,help= "SEBASTIAN FIX THIS ONE IDK")

    #sigma = st.slider("Sigma (noise amplitude)", 0.01, 0.4, value=0.2, step=0.01)
    #tau = st.slider("Tau (noise timescale)", 105, 3500, value=500, step=50)

    cadence = st.slider('Observation Cadence', 1, 50, value=4, step=1, help = "Observation cadence for time array used to generated OBSERVED light curve")

    

    if MODEL_FILES:
        model_name = st.selectbox( "Model", MODEL_FILES,format_func=lambda p: MODEL_LABELS.get(p.split("/")[-1], p),help="Deep learning model used for prediction. ts_cnn = time series (1D) convolutional neural network, spec_cnn = spectrogram based (2D) convolutional neural network",)
        #model_name = st.selectbox("Model", MODEL_FILES, help="Deep learning model used for prediction. ts_cnn = time series (1D) convolutional neural network, spec_cnn = spectrogram based (2D) convolutional neural network")
    else:
        model_name = None
        st.warning("No .pt model found. Put your model file(s) next to streamlit_app.py.")

    predict_clicked = st.button("Predict", type="primary", disabled=model_name is None)

# Bulid light curve from slider-selected arguments
params = (is_periodic, Mtot, q, P, inc, ecc, fs, pomega, alphanu, sigma, tau, int(seed), cadence)
t, y, per, prim_pos, sec_pos = make_lightcurve(*params, t_latent=t_latent)

primx, primy, primz = prim_pos[:, :int(P)] # unpacking orbital positions
secx, secy, secz = sec_pos[:, :int(P)]


# Right side: lightcurve plot
# Right side: lightcurve or spectrogram
is_2d_model = model_name is not None and MODEL_REGISTRY.get(model_name.split("/")[-1], (None, None))[1] == "2d"
show_spec = False
if is_2d_model:
    show_spec = st.checkbox("Show spectrogram instead of lightcurve")

if show_spec:
    fig = spectrogram_figure(y, period=P if is_periodic else None)
    
else:
    fig = plt.figure(figsize=(11, 9))

    subfigs = fig.subfigures(2, height_ratios=[0.8, 1], hspace=0.15)
    ax_lc = subfigs[0].subplots()
    axs_orbit = subfigs[1].subplots(1, 2, gridspec_kw={'wspace': 0.25, }, )

    ax_lc.scatter(t, y, s=3, color='black', label='Observed Light Curve')
    ax_lc.plot(t_latent, per, lw=0.75, color=(0, .4, 1, .75), label='Periodic Signal')

    ax_lc.set_xlabel("Time [days]", fontsize=15)
    ax_lc.set_ylabel("Brightness [magnitudes]", fontsize=15)
    ax_lc.invert_yaxis()
    ax_lc.set_title("Simulated lightcurve", fontsize=22)
    ax_lc.legend()

    # Orbit plots
    axs_orbit[0].scatter(0, 0, marker='x', lw=2, color=(0, 0, 0, 0.25))
    axs_orbit[0].plot(primy, primx, lw=1, color=(0.8, 0, 0))
    axs_orbit[0].plot(secy, secx, lw=1, c=(0, .4, 1))

    axs_orbit[1].scatter(0, 0, marker='x', lw=2, color=(0, 0, 0, 0.25))
    axs_orbit[1].plot(primy, primz, lw=0.5, c=(0.8, 0, 0), label='Primary')
    axs_orbit[1].plot(secy, secz, lw=0.5, c=(0, .4, 1), label='Secondary')

    # This part just ensures the orbit axes are always square and have the correct aspect ratio, so it's obvious when an orbit is eccentric
    xmax = max(np.abs(axs_orbit[0].get_xlim()))
    ymax = max(np.abs(axs_orbit[0].get_ylim()))
    maxlim = max(xmax, ymax)
    axs_orbit[0].set_xlim(-maxlim, maxlim)
    axs_orbit[0].set_ylim(-maxlim, maxlim)

    xmax = max(np.abs(axs_orbit[1].get_xlim()))
    ymax = max(np.abs(axs_orbit[1].get_ylim()))
    maxlim = max(xmax, ymax)
    axs_orbit[1].set_xlim(-maxlim, maxlim)
    axs_orbit[1].set_ylim(-maxlim, maxlim)

    axs_orbit[0].set_title("Edge-on (observer's) view")
    axs_orbit[1].set_title("Top-down view")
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
