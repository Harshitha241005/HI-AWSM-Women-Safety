# HI-AWSM - Smart Women Safety Intelligence System
**Hybrid Intelligence Architecture for Autonomous Women Safety Management** - *Predict. Protect. Prevent.*

A complete web application (Flask backend + Bootstrap/Chart.js/Leaflet front end + SQLite database) that estimates the safety threat of a
location and time from crime data: geospatial risk, temporal crime patterns, hybrid feature fusion, five machine-learning models,
adaptive decision fusion, LOW/MEDIUM/HIGH threat classification, P1-P4 emergency prioritisation, nearest police stations,
history, and PDF/CSV/JSON reports.

> **Important.** Output is an *AI-based risk estimate* for decision support. It is not a guarantee of safety or danger and the
> application **never contacts the police or any authority**. In an emergency call 112 (India) yourself.

---------------------------------------------------------------------------------------------------

## 1. Quick start (Windows + Visual Studio Code)

1. Install **Python 3.12** from python.org (tick **Add python.exe to PATH**). Python 3.9 or newer works.
2. Extract the ZIP and open the folder in VS Code (**File > Open Folder**).
3. Open the VS Code terminal (**Ctrl + `**) and run:  `setup.bat`   (or double-click it)
   - finds Python, creates the virtual environment, installs the packages, creates the database,
     registers the *synthetic demonstration dataset* and trains the five models (1-3 minutes).
4. Run:  `run.bat`   - starts the server and opens **Microsoft Edge** (or **Google Chrome** if Edge is missing) at **http://127.0.0.1:5000**.
5. Click **Register**, create an account, log in - and follow the workflow below.

Keep the black server window open while you use the application. Press **Ctrl+C** in it to stop.

**Internet is needed in the browser** for the page libraries (Bootstrap, Chart.js, Leaflet, Font Awesome from CDNs) and the map tiles (OpenStreetMap).
The Python side runs fully offline after `setup.bat`.

## 2. Workflow (as in the project specification)

Home > Register > Login > Dashboard > **Dataset Management** (upload / preprocess / activate) > **Geospatial** and **Temporal** analysis >
**Hybrid Feature Fusion** > **AI Prediction Models** (train, compare) > **Adaptive Decision Fusion** > **Safety Assessment**
(threat level + priority + explanation + nearest stations) > saved to **Historical Records** > **Reports** (PDF / CSV / JSON).

## 3. Modules

| Module | What it does |
|---|---|
| Landing page | Hero, objectives, features, methodology, classification and prioritisation explained, workflow |
| Authentication | Register, login by username or e-mail, remember me, logout, profile, password change; hashed passwords, CSRF protection |
| Dashboard | Totals, level counts, P1 alerts, average score; charts for threat distribution, monthly trend, 3-hour pattern, risk zones, model performance - all from the database |
| Dataset Management | CSV upload, NCRB-format recognition, validation, missing-value and duplicate analysis, feature summary, category distribution, preview, preprocessing, activation |
| Safety Assessment | Leaflet map + form -> real backend pipeline -> threat score, level, priority, geospatial/temporal risk, five model predictions, explanation, actions, nearest stations |
| Geospatial Intelligence | District risk map (R_g), risk zones, category distribution, yearly trend, top districts (district-level, never invented incident points) |
| Temporal Analysis | Monthly trend, eight 3-hour intervals, month x interval heat map, T_c table, per-district filter |
| Hybrid Feature Fusion | Feature groups and descriptions, importance, the fused feature vector for any district/time |
| AI Prediction Models | SVM, Random Forest, XGBoost, ANN, LSTM: training with live progress, accuracy / precision / recall / F1 / ROC-AUC, confusion matrices, ROC curves, training and testing time |
| Adaptive Decision Fusion | alpha_j = softmax(kappa * validation AUC_j); failed models are skipped safely; configuration stored as JSON |
| Threat Classification | LOW / MEDIUM / HIGH thresholds chosen on validation data, reliability table, contributing features |
| Emergency Prioritisation | Documented P1-P4 policy (E_p = 0.7 P_th + 0.3 R_g with two guard rules); recommendations only |
| Police Stations | Haversine distances, ascending order, directions links; stations only from **your** CSV or an optional OpenStreetMap import |
| Historical Records | Search, date / location / level / priority filters, details, comparison of two records, CSV export; private per user |
| Reports | PDF per assessment (charts included), CSV (history / predictions / model metrics), JSON |

## 4. Data - please read

* The application ships **no real crime records**. On first start it generates a **synthetic NCRB-style dataset** (48 anonymised districts D01-D48,
  2012-2022, month x 3-hour slot x 7 crime categories). Everywhere it appears it is labelled **SYNTHETIC DEMONSTRATION DATA**.
  Synthetic records are never presented as genuine NCRB data.
* **Real NCRB data:** Dataset Management > upload a CSV and choose *Real NCRB data*. NCRB publishes **annual district totals only**; without month/time
  columns the application spreads totals over months and 3-hour slots with a generic profile and **flags this as an assumption** in the dataset report
  and on the Temporal page. Latitude/longitude columns are needed for the map features (NCRB tables do not contain them).
* **Police stations:** none are bundled (no invented stations, phone numbers or locations). Upload a verified CSV (`name,latitude,longitude[,district,address,phone]`)
  on the Police Stations page, or import community data around a point from OpenStreetMap (needs internet; labelled and to be verified).
* **No leakage:** chronological split (last 2 years = test, 2 before = validation, rest = training); R_g, T_c, the scaler, the severity share and the
  "typical history" come from training years only; fusion weights and thresholds from validation years only.

## 5. Measured results on the synthetic demonstration data

Test years 2021-2022, high-threat class, decision thresholds chosen on the validation years. These numbers were produced by running `setup.bat`'s training step
(your own run will differ slightly with library versions). They describe the synthetic data, **not real-world crime prediction accuracy**.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Implementation |
|---|---|---|---|---|---|---|
| SVM | 0.851 | 0.806 | 0.795 | 0.801 | 0.911 | scikit-learn SVC (RBF kernel, C=2, probability outputs) |
| Random Forest | 0.858 | 0.842 | 0.767 | 0.803 | 0.926 | scikit-learn RandomForestClassifier (200 trees, depth 14) |
| XGBoost | 0.855 | 0.797 | 0.823 | 0.810 | 0.929 | scikit-learn HistGradientBoostingClassifier (xgboost package not installed) |
| ANN | 0.855 | 0.794 | 0.830 | 0.812 | 0.929 | scikit-learn MLPClassifier (64-32, ReLU, early stopping) |
| LSTM | 0.851 | 0.802 | 0.800 | 0.801 | 0.927 | NumPy LSTM (24 hidden units, Adam, BPTT) - no deep-learning framework required |
| **Adaptive Decision Fusion** | 0.851 | 0.781 | 0.839 | 0.809 | 0.930 | weights from validation AUC |

Observed share of really high-threat slots per predicted level (test years): LOW: 4.2 %, MEDIUM: 21.7 %, HIGH: 78.1 %.

## 6. Technology and deliberate differences from the specification

Front end: HTML5, CSS3, JavaScript, Bootstrap 5, Chart.js, Font Awesome, Leaflet. Backend: Python, Flask. ML: NumPy, pandas, scikit-learn, joblib, Matplotlib
(+ XGBoost if installed). Reports: ReportLab. Database: SQLite.

| Specified | What was built | Why |
|---|---|---|
| SQLAlchemy | Python's built-in `sqlite3` with a small data-access layer (`models.py`); the tables, columns and relationships are exactly the specified ones | The build environment had no network, so SQLAlchemy could not be installed and everything had to be tested for real |
| Flask-Login, Flask-WTF | Flask sessions + Werkzeug password hashing + a built-in CSRF token check (`security.py`) | same reason; fewer packages also makes `setup.bat` more reliable |
| XGBoost | Used when installed (`requirements-optional.txt`); otherwise scikit-learn gradient boosting (same family) - the Models page states which one ran | the xgboost package was not available in the build environment, so that path is covered by the fallback only |
| TensorFlow / Keras (optional) | ANN = scikit-learn MLP; LSTM = hand-written NumPy LSTM with back-propagation through time | no heavy install; gradients verified against finite differences in the tests |
| Images of women's safety, smart city ... | Original local **SVG illustrations** and logo (`static/images`) | no stock photos could be downloaded; all artwork is local and drawn for this project |
| Local libraries | Bootstrap, Chart.js, Leaflet, Font Awesome load from CDNs | could not be downloaded in the build environment |

Tested with: Python 3.12.3, Flask 3.1.3, NumPy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, Matplotlib 3.11.2, ReportLab 5.0.1, joblib 1.6.0.

## 7. Project structure

```
HI_AWSM_Women_Safety/
  app.py  config.py  models.py  security.py  launcher.py
  requirements.txt  requirements-optional.txt  setup.bat  run.bat  .env.example  README.md
  algorithms/   geospatial_intelligence  temporal_analysis  feature_fusion  svm_model  random_forest  xgboost_model
                ann_model  lstm_model  lstm_numpy  adaptive_decision_fusion  threat_classifier
  services/     dataset_service  preprocessing_service  training_service  assessment_service  police_station_service
                history_service  report_service  analytics_service
  routes/       auth  dashboard  assessment  geospatial  temporal  models  prioritisation  police_stations  history  reports  datasets
  templates/    (24 HTML templates)      static/  css  js  images
  database/  uploads/  reports/  trained_models/  data/  instance/      tests/
```

## 8. Tests

`venv\Scripts\python.exe -m unittest discover -s tests -t . -v`  -> 41 tests: registration / login / CSRF / open-redirect, the full assessment workflow and its
consistency rules, per-user privacy, persistence, input validation, Haversine, R_g / T_c, leakage checks, fusion, classification, priority rules, LSTM gradient check,
preprocessing (annual-totals expansion, cleaning), database constraints and cascades, SQL-injection safety, PDF / CSV / JSON reports, police-station sorting / validation /
CSV and OpenStreetMap parsing (with a mocked response), and the rendering of every page.

**Not covered by automated tests:** the browser-side JavaScript (charts, maps) was syntax-checked but could not be run in a real browser in the build environment;
`setup.bat` / `run.bat` could not be executed (they were reviewed, and their Python logic - Edge/Chrome selection, waiting for the server - is tested); the live OpenStreetMap
download needs internet and was tested only with a mocked response; the real XGBoost library was not available.

## 9. Security

Password hashing (Werkzeug), session cookies (HttpOnly, SameSite=Lax), CSRF token on every state-changing request, login required on every module, per-user record
isolation (queries always filter by user), parameterised SQL, upload extension / size limits (20 MB) and `secure_filename`, safe redirects, generic error pages,
secrets from `.env` or an auto-generated `instance/secret.key`. For a real deployment you would additionally need HTTPS, rate limiting and a production server.

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `setup.bat`: "Python 3.9 or newer was not found" | Install Python 3.12 and tick *Add python.exe to PATH*, then run `setup.bat` again |
| `pip` cannot find numpy / is very old | You are using an old Python (3.6). Install 3.12; `setup.bat` then rebuilds the virtual environment |
| Pages look unstyled, maps or charts are empty | The browser has no internet (CDN libraries / map tiles) |
| "No trained models" | Open *AI Prediction Models* > *Train models* (or run `setup.bat` again) |
| Port 5000 is busy | Edit `PORT=` in `.env` |
| Reset everything | Close the server, delete the `database`, `uploads`, `trained_models` contents and `instance\secret.key`, run `setup.bat` |

## 11. Limitations

* A learning / capstone prototype, not a production safety system. Synthetic data reflects only the patterns built into the generator.
* The target is "a high-incident 3-hour slot in a district", a proxy for danger, not a prediction about an individual.
* Real NCRB data has annual district totals only; temporal detail is then assumed (and flagged).
* Travel context only tailors the suggested precautions; it is not a model input because no data supports that.
