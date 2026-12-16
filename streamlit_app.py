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
def preprocess(y):
    y = (y - y.mean()) / max(y.std(), 1e-20)  # placeholder, replace me
    return y.astype(np.float32)

# ----------------------------------------------------------------------------
# Model loading (cached so each file loads only once)
# ----------------------------------------------------------------------------

model_name_dict = {
    'Time-Series-based (1D) CNN': 'ts_cnn.pt',
    'Spectrogram-based (2D) CNN': 'spec_cnn.pt',
    'Time-Series-based Transformer': 'ts_transformer.pt',
    'Spectrogram-based Transformer': 'spec_transformer.pt',
}

model_filelist = glob.glob("models/*.pt")

MODEL_REGISTRY = { # Stitches each .pt file to its corresponding model
    'ts_cnn.pt': (cnn1d, "Time-Series-based (1D) CNN"),
    'spec_cnn.pt': (cnn2d, "Spectrogram-based (2D) CNN"),
    'ts_transformer.pt': (IrregularStem, "Time-Series-based Transformer"),
    'spec_transformer.pt': (None, 'Spectrogram-based Transformer'),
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
    with st.container(key="stoch"):
        sigma = st.slider("Sigma (noise amplitude)", 0.01, 0.4, value=0.2, step=0.01,
                         help="Amplitude of the stochastic variability (Damped Random Walk process)")
        tau = st.slider("Tau (noise timescale)", 105, 3500, value=500, step=50,
                        help="Characteristic timescale of the stochastic variability (Damped Random Walk process).")
        seed = st.number_input("Random seed", value=0, step=1, help = "Seed for generating random stochastic noise")

    st.divider()
    is_periodic = st.checkbox("Periodic signal (binary)", value=True)

    log10_Mtot = st.slider("log10(Mass)", 7, 11, 9, step=0.01, disabled=not is_periodic,
                        help="Logarithm of the Total Mass of the binary in solar mass units.")
    Mtot = 10**log10_Mtot
    q = st.slider("Mass ratio", 0.05, 1, value=0.5, step=0.05, disabled=not is_periodic, 
                  help="""Ratio of the two black hole's masses. 
A value of 1 means equal mass.""")
    P = st.slider("Orbital Period", 150, 3500, value=1000, step=50, disabled=not is_periodic, 
                  help= "Orbital Period of the binary in days.")
    inc = st.slider("Inclination angle", 0, np.pi / 2. - 0.01, value=np.radians(80.), step=0.01, disabled=not is_periodic, 
                    help="""Tilt of orbital plane as seen by an obsever in radians.
pi/2 is edge-on)""")
    ecc = st.slider("Eccentricity", 0, 0.99, value=0.2, step=.01, disabled=not is_periodic, 
                    help="""Eccentricity of orbit.
A value of 0 produces a circular orbit.""")
    fs = st.slider("Fraction of secondary light", 0, 1, value=0.75, step=.01, disabled=not is_periodic, 
                   help="""Fraction of light contributed by secondary black hole.
A value of 1 means all of the binary's light comes from the smaller secondary (a reasonable assumption!)""")
    
    pomega = st.slider("Argument of pericenter", 0, 2 * np.pi, value=0, step=.05, disabled=not is_periodic, 
                       help="""Orbital phase at which orbit reaches periapsis (closest approach) in radians.
For circular orbits, this changes the phase of the periodic signal. For eccentric orbits, this changes the phase and shape.""")
    
    alphanu = st.slider("Spectral index", -2., 1., value=-0.4, step=.05, disabled=not is_periodic, 
                        help="Index of power-law fit to object's spectrum.")

    cadence = st.slider('Observation Cadence', 1, 50, value=4, step=1, 
                        help="""Observational cadence for observed light curve.
15-50 are realistic values for actual 10-year light curves. Slower cadence makes light curves harder to classify!""")

    
    if model_filelist:
        model_key = st.selectbox("Model", model_name_dict.keys().tolist(), 
                                  help="""Deep learning model used for prediction.
                                  'ts_cnn' = time-series-based (1D) Convolutional Neural Network;
                                  'spec_cnn' = spectrogram-based (2D) Convolutional Neural Network""")

        model_name = model_name_dict[model_key]

    else:
        model_name = None
        st.warning("No .pt model found.")

    predict_clicked = st.button("Predict", type="primary", disabled=model_name is None)


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------
params = (is_periodic, Mtot, q, P, inc, ecc, fs, pomega, alphanu, sigma, tau, int(seed), cadence)
t, y, per, prim_pos, sec_pos = make_lightcurve(*params, t_latent=t_latent) # Building light curve
primx, primy, primz = prim_pos[:, :int(P)] # unpacking orbital positions
secx, secy, secz = sec_pos[:, :int(P)]

fig = plt.figure(figsize=(11, 9))

# Light curve plot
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

axs_orbit[0].set_xticks([])
axs_orbit[0].set_yticks([])
axs_orbit[1].set_xticks([])
axs_orbit[1].set_yticks([])
axs_orbit[0].set_title("Edge-on (observer's) view", fontsize=18)
axs_orbit[1].set_title("Top-down view", fontsize=18)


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
