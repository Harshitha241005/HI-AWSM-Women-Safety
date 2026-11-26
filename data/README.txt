DATA FOLDER
===========
You normally do not need to put anything here: the application creates the clearly labelled SYNTHETIC demonstration
dataset itself on first start (stored under uploads/).

To use real NCRB data, open "Dataset Management" in the application and upload a CSV (a header template can be downloaded
there).  Required columns: district, year and the seven NCRB crime categories.  Optional: state, latitude, longitude,
month, time_slot (0-7) or hour, pop_density, lighting, police_density.

Police stations: open "Nearby Police Stations" and upload a CSV with the columns  name, latitude, longitude
(optional: district, address, phone).  Only stations you supply (or import from OpenStreetMap) are ever shown.
