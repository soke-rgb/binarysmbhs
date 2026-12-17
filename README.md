# To access the web app go to https://binarysmbhs.streamlit.app/

## Files:

* **streamlit_app.py** : this is the file that codes the web app through Streamlit. Controls site appearance and runs the predictions

* **requirements.txt** : required packages to run the app

* **sims_for_transformer.py** : contains the function to generate lightcurve + orbital data from binary + noise parameters

* **models.py** : defines classes for each neural network architecture



## .pt files contain the weights for the various pretrained neural network models used to predict user's generated lightcurve class:

* **ts_cnn.pt** : time series convolutional neural network (1D CNN)

* **spec_cnn.pt** : spectrogram convolutional neural network (2D CNN) 

* **ts_transformer.pt** : time series transformer 
