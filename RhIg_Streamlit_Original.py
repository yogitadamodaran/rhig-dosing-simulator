import streamlit as st
st.set_page_config(page_title="RhIg Dose Calculator", layout="wide", page_icon="🩺")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from io import BytesIO
from sklearn.mixture import GaussianMixture
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

# Try to import XGBoost and SHAP with graceful fallback
try:
    import xgboost as xgb
    import shap
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    st.warning("XGBoost or SHAP not installed. Personalized prediction features will be limited.")


class PersonalizedRhIgModel:
    """
    XGBoost + SHAP + Softmax for personalized RhIg dosing
    
    This model provides truly personalized feature weights for each patient
    by using SHAP values to understand feature contributions and converting
    them to weights via softmax normalization.
    """
    
    def __init__(self):
        self.model = None
        self.explainer = None
        self.is_trained = False
        self.feature_names = [
            'Fetal_hemorrhage_volume',
            'Previous_pregnancies',
            'Preeclampsia',
            'Placental_condition_score',
            'Delivery_mode_score',
            'BMI',
            'Gestational_age',
            'Systolic_BP',
            'Diastolic_BP',
            'Proteinuria',
            'Sensitization_History',
            'Indirect_Coombs_Test'
        ]
        
        self.feature_mins = np.array([
            0.5, 0, 0, 0, 0, 15, 20, 90, 60, 10, 0, 0
        ])

        self.feature_maxs = np.array([
            150, 5, 1, 1, 1, 40, 42, 160, 100, 2000, 1, 1
        ])
        
        # Training metrics
        self.train_mae = None
        self.val_mae = None
        
    def train(self, X, y):
        """
        Train XGBoost model on patient data
        
        Parameters:
        -----------
        X : pd.DataFrame
            Feature matrix with columns matching self.feature_names
        y : pd.Series or np.array
            Target variable (Personalized_RhIg_dose)
        """
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost is not available")
        
        # Ensure we have the right columns
        X = X[self.feature_names].copy()
        
        # Handle missing values
        X = X.fillna(X.median())
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train XGBoost model
        self.model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            random_state=42,
            objective='reg:squarederror'
        )
        
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        
        # Calculate training metrics
        train_pred = self.model.predict(X_train)
        val_pred = self.model.predict(X_val)
        self.train_mae = mean_absolute_error(y_train, train_pred)
        self.val_mae = mean_absolute_error(y_val, val_pred)
        
        # Create SHAP explainer
        self.explainer = shap.TreeExplainer(self.model)
        
        self.is_trained = True
        
        return {
            'train_mae': self.train_mae,
            'val_mae': self.val_mae,
            'n_train': len(X_train),
            'n_val': len(X_val)
        }
    
    def get_shap_values(self, patient_features):
        """
        Get SHAP values for a single patient
        
        Parameters:
        -----------
        patient_features : dict or pd.DataFrame
            Patient feature values
            
        Returns:
        --------
        np.array : SHAP values for each feature
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before getting SHAP values")
        
        # Convert to DataFrame if dict
        if isinstance(patient_features, dict):
            patient_df = pd.DataFrame([patient_features])[self.feature_names]
        else:
            patient_df = patient_features[self.feature_names].copy()
        
        # Handle missing values
        patient_df = patient_df.fillna(patient_df.median())
        
        # Get SHAP values
        shap_values = self.explainer.shap_values(patient_df)
        
        if len(shap_values.shape) == 1:
            return shap_values
        return shap_values[0]
    
    def get_patient_weights(self, patient_features):
        """
        Calculate patient-specific weights using SHAP + Softmax
        
        The weights represent how important each feature is for THIS specific
        patient's dose calculation, based on their individual characteristics.
        
        Parameters:
        -----------
        patient_features : dict
            Patient feature values
            
        Returns:
        --------
        dict : Feature weights (sum to 1.0)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before calculating weights")
        
        # Get SHAP values
        shap_values = self.get_shap_values(patient_features)
        
        # Use absolute values for importance (direction doesn't matter for weight)
        abs_shap = np.abs(shap_values)
        
        # Apply softmax to convert to weights
        # Using temperature scaling to avoid extreme weights
        temperature = 1.0
        exp_shap = np.exp(abs_shap / temperature)
        weights = exp_shap / exp_shap.sum()
        
        # Create dictionary
        weight_dict = {name: float(w) for name, w in zip(self.feature_names, weights)}
        
        return weight_dict
    
    def normalize_features(self, patient_features):
        """
        Normalize patient features to [0, 1] range
        
        Parameters:
        -----------
        patient_features : dict
            Raw patient feature values
            
        Returns:
        --------
        dict : Normalized feature values
        """
        normalized = {}
        for i, name in enumerate(self.feature_names):
            value = patient_features.get(name, 0)
            # Clip to bounds and normalize
            value = np.clip(value, self.feature_mins[i], self.feature_maxs[i])
            normalized[name] = (value - self.feature_mins[i]) / (self.feature_maxs[i] - self.feature_mins[i])
        return normalized
    
    def predict_dose(self, patient_features):
        """
        Calculate personalized dose with uncertainty quantification
        
        Parameters:
        -----------
        patient_features : dict
            Patient feature values
            
        Returns:
        --------
        dict : Contains dose, confidence interval, weights, and contributions
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before predicting")
        dose_min, dose_max = 50, 700
        # Get patient-specific weights
        weights = self.get_patient_weights(patient_features)
        
        # Normalize features
        normalized = self.normalize_features(patient_features)
        
        

        # Get XGBoost prediction
        patient_df = pd.DataFrame([patient_features])[self.feature_names]
        patient_df = patient_df.fillna(patient_df.median())
        xgb_prediction = self.model.predict(patient_df)[0]
        xgb_prediction = np.clip(xgb_prediction, dose_min, dose_max)

        # Use as final dose
        personalized_dose = xgb_prediction
        
        
        # Calculate uncertainty based on model confidence
        # Higher uncertainty when prediction is in mid-range (less certain)
        # Lower uncertainty at extremes (more certain)
        confidence = max(min(xgb_prediction / dose_max, 1.0), 0.5)
        uncertainty = 50 * (1 - confidence) + self.val_mae * 0.5
        
        # 95% confidence interval
        ci_lower = max(dose_min, personalized_dose - 1.96 * uncertainty)
        ci_upper = min(dose_max, personalized_dose + 1.96 * uncertainty)
        
        
        # Calculate feature contributions
        contributions = {
            name: normalized[name] * weights[name] * (dose_max - dose_min)
            for name in self.feature_names
        }
        
        # Get SHAP values for detailed explanation
        shap_values = self.get_shap_values(patient_features)
        shap_contributions = {name: float(sv) for name, sv in zip(self.feature_names, shap_values)}
        
        return {
            'personalized_dose': round(personalized_dose, 1),
            'xgb_prediction': round(xgb_prediction, 1),
            'ci_lower': round(ci_lower, 1),
            'ci_upper': round(ci_upper, 1),
            'uncertainty': round(uncertainty, 2),
            'confidence': round(confidence, 3),
            'weights': weights,
            'normalized_features': normalized,
            'contributions': contributions,
            'shap_values': shap_contributions,
        }
    
    def get_population_weight_distribution(self, X):
        """
        Calculate weight distribution across all patients
        
        Parameters:
        -----------
        X : pd.DataFrame
            Feature matrix for multiple patients
            
        Returns:
        --------
        pd.DataFrame : Weight statistics for each feature
        """
        if not self.is_trained:
            raise ValueError("Model must be trained")
        
        all_weights = []
        for idx in range(len(X)):
            patient = X.iloc[idx].to_dict()
            weights = self.get_patient_weights(patient)
            all_weights.append(weights)
        
        weights_df = pd.DataFrame(all_weights)
        
        stats = pd.DataFrame({
            'Feature': self.feature_names,
            'Mean Weight': weights_df.mean().values,
            'Std Weight': weights_df.std().values,
            'Min Weight': weights_df.min().values,
            'Max Weight': weights_df.max().values,
            'Fixed Weight': [np.nan for _ in self.feature_names]
        })
        
        return stats


# Styling
st.markdown("""
    <style>
        .hero-banner {
            background: linear-gradient(to right, #740000, #a80000);
            padding: 1.8rem;
            text-align: center;
            color: white;
            border-radius: 8px;
            margin-bottom: 1rem;
            box-shadow: 0 2px 8px rgba(0,0,0,0.4);
        }

        .hero-banner h1 {
            font-size: 2.6 rem;
            font-weight: 800;
            margin: 0;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }

        h2.section-title {
            font-size: 1.8rem !important;
            margin-top: 2rem;
            color: #c9d1d9 !important;
        }
        
        .dose-display {
            font-size: 3rem;
            font-weight: bold;
            text-align: center;
            padding: 1rem;
            border-radius: 10px;
            margin: 1rem 0;
        }
        
        .dose-normal {
            background-color: #1a472a;
            color: #4ade80;
        }
        
        .dose-high {
            background-color: #7c2d12;
            color: #fb923c;
        }
        
        .dose-very-high {
            background-color: #7f1d1d;
            color: #f87171;
        }
        
        .weight-card {
            background-color: #1e293b;
            padding: 1rem;
            border-radius: 8px;
            margin: 0.5rem 0;
        }
    </style>

    <div class="hero-banner">
        <h1>🩺 Personalized RhIg Dosage Simulator</h1>
    </div>
""", unsafe_allow_html=True)

st.markdown("""
    <style>
        /* General body styling */
        body, .main {
            background-color: #0d1117;
            color: #c9d1d9;
        }

        /* Sidebar background */
        section[data-testid="stSidebar"] {
            background-color: #5f0404 ;
        }

        /* Make ALL sidebar radio labels white */
        section[data-testid="stSidebar"] [role="radiogroup"] label {
            color: white !important;
            font-weight: bold !important;
        }

        /* Selected/active radio item */
        section[data-testid="stSidebar"] [role="radiogroup"] > div[aria-checked="true"] label {
            color: #00ffcc !important;
        }

        section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
            color: #dddddd !important;
        }

        /* Force ALL text in sidebar to white */
        section[data-testid="stSidebar"] * {
            color: white !important;
        }
        h2.section-title {
            color: 	#333333 !important; 
            font-size: 3rem !important;
            font-weight: bold;
        }

        /* Buttons */
        .stButton>button {
            background-color: #238636;
            color: white;
            border-radius: 8px;
            padding: 0.4em 1em;
            font-weight: bold;
        }

        /* Download button */
        .stDownloadButton button {
            background-color: #6f42c1;
            color: white;
            border-radius: 8px;
            font-weight: bold;
        }

        /* Table Styling */
        .stDataFrame, .stTable {
            background-color: #0d1117;
            color: #c9d1d9;
        }

        /* Expanders */
        .st-expanderHeader {
            background-color: #161b22 !important;
            color: #c9d1d9 !important;
        }
    </style>
""", unsafe_allow_html=True)


@st.cache_data
def fit_gmm(data, n_components=3):
    data = data.dropna().values.reshape(-1, 1)
    gmm = GaussianMixture(n_components=n_components, random_state=42)
    gmm.fit(data)
    return gmm


def get_closest_component(gmm, real_value):
    means = gmm.means_.flatten()
    return np.argmin(np.abs(means - real_value))



def simulate_from_component(gmm, component_index, max_std=5):
    mean = float(gmm.means_[component_index, 0])
    variance = float(gmm.covariances_[component_index, 0, 0])
    std = min(float(np.sqrt(variance)), float(max_std))

    simulated_value = np.random.normal(loc=mean, scale=std)
    return round(float(simulated_value), 2)



def simulate_value(real_value, gmm, max_std=5):
    comp = get_closest_component(gmm, real_value)
    return simulate_from_component(gmm, comp, max_std)


@st.cache_data
def generate_data(n=500):
    np.random.seed(1)
    df = pd.DataFrame()
    base_df = pd.DataFrame()

    base_df['Mothers_age'] = np.random.normal(26, 5, size=n)
    base_df['Systolic_BP'] = np.random.normal(120, 12, size=n)
    base_df['Diastolic_BP'] = np.random.normal(75, 8, size=n)
    base_df['BMI'] = np.random.normal(24, 4, size=n)
    base_df['Proteinuria'] = np.random.lognormal(mean=np.log(60), sigma=0.6, size=n).clip(10, 1200)
    base_df['Fetal_hemorrhage_volume'] = np.random.lognormal(mean=np.log(4.5), sigma=0.4, size=n).clip(0.5, 150)

    log_proteinuria = np.log(base_df['Proteinuria'])
    log_fmh = np.log(base_df['Fetal_hemorrhage_volume'])

    gmm_prot = fit_gmm(log_proteinuria, n_components=5)
    gmm_fmh = fit_gmm(log_fmh, n_components=5)
    df['Mothers_age'] = np.round(base_df['Mothers_age'] + np.random.normal(0, 1.5, n), 1)
    df['Systolic_BP'] = np.round(base_df['Systolic_BP'] + np.random.normal(0, 3, n), 0)
    df['Diastolic_BP'] = np.round(base_df['Diastolic_BP'] + np.random.normal(0, 3, n), 0)
    df['BMI'] = np.round(base_df['BMI'] + np.random.normal(0, 1.5, n), 1)
    df['Proteinuria'] = log_proteinuria.apply(lambda x: simulate_value(x, gmm_prot, max_std=0.3)).apply(np.exp).clip(10, 2000).round(2)
    df['Fetal_hemorrhage_volume'] = log_fmh.apply(lambda x: simulate_value(x, gmm_fmh, max_std=0.3)).apply(np.exp).clip(0.5, 1500).round(2)

    df['Mothers_Rh'] = np.random.choice(['Positive', 'Negative'], n, p=[0.6, 0.4])
    df['Fetus_Rh'] = np.random.choice(['Positive', 'Negative'], n, p=[0.7, 0.3])
    df['Gestational_age'] = np.random.randint(20, 41, n)
    df['Previous_pregnancies'] = np.random.randint(0, 4, n)

    df['Indirect_Coombs_Test'] = np.where(
        (df['Mothers_Rh'] == 'Negative') & (df['Fetus_Rh'] == 'Positive'),
        np.random.choice([1, 0], size=n, p=[0.2, 0.8]),
        0
    )
    df['Sensitization_History'] = df['Indirect_Coombs_Test']
    df['Placental_condition'] = np.random.choice(['Normal', 'Abruption', 'Previa'], size=n, p=[0.91, 0.08, 0.01])
    df['Delivery_mode'] = np.random.choice(['Vaginal', 'Cesarean'], size=n, p=[0.89, 0.11])

    df['Preeclampsia'] = np.where(
        ((df['Systolic_BP'] >= 140) | (df['Diastolic_BP'] >= 90)) & (df['Proteinuria'] >= 300),
        1, 0
    ).astype(float)

    df['Needs_RhIg'] = np.where(
        (df['Mothers_Rh'] == 'Negative') &
        (df['Sensitization_History'] == 0) &
        (df['Fetus_Rh'] == 'Positive'),
        1, 0
    )

    df['RhIg_dose_approx'] = np.where(df['Needs_RhIg'] == 1,
                                      np.ceil(df['Fetal_hemorrhage_volume'] / 30 * 300),
                                      0)
    df['RhIg_dose_approx'] = np.where(
        (df['RhIg_dose_approx'] > 0) & (df['Preeclampsia'] == 1),
        df['RhIg_dose_approx'] + 50,
        df['RhIg_dose_approx']
    )

    df['Systolic_BP_noisy'] = np.round(df['Systolic_BP'] + np.random.normal(0, 5, n), 0)
    df['Diastolic_BP_noisy'] = np.round(df['Diastolic_BP'] + np.random.normal(0, 5, n), 0)
    df['Proteinuria_noisy'] = np.round((df['Proteinuria'] + np.random.normal(0, 5, n)).clip(10, 500), 1)

    df.loc[np.random.choice(df.index, int(0.05*n), replace=False), 'Proteinuria_noisy'] = np.nan
    df.loc[np.random.choice(df.index, int(0.05*n), replace=False), 'BMI'] = np.nan

    placental_map = {'Normal': 0, 'Previa': 0.5, 'Abruption': 1.0}
    delivery_map = {'Vaginal': 0, 'Cesarean': 1}
    df['Placental_condition_score'] = df['Placental_condition'].map(placental_map)
    df['Delivery_mode_score'] = df['Delivery_mode'].map(delivery_map)

    # ===============================
# Physiologically-based RhIg dose
# ===============================

# Base dose from ACOG rule
# 300 mcg protects 30 ml fetal blood
# -> 10 mcg per ml

    base_dose = 10 * df['Fetal_hemorrhage_volume']

# Risk multipliers from literature
    risk_multiplier = (
        (1 + 0.15 * df['Previous_pregnancies'])     # sensitization risk
        * (1 + 0.25 * df['Preeclampsia'])           # vascular injury
        * (1 + 0.30 * df['Placental_condition_score'])  # abruption/previa
        * (1 + 0.20 * df['Delivery_mode_score'])    # cesarean
        * (df['Gestational_age'] / 40)              # fetal growth scaling
    )

# Add clinical variability (noise)
    noise = np.random.normal(0, 20, len(df))

# Final personalized dose
    df['Personalized_RhIg_dose'] = np.clip(
        50 + base_dose * risk_multiplier + noise,
        50,
        700
    )



    return df


@st.cache_resource
def train_personalized_model(_df):
    """Train the XGBoost + SHAP model on the dataset"""
    if not XGBOOST_AVAILABLE:
        return None, None
    
    model = PersonalizedRhIgModel()
    
    # Filter to patients who need RhIg
    df_rhig = _df[_df['Needs_RhIg'] == 1].copy()
    
    if len(df_rhig) < 50:
        return None, "Not enough patients requiring RhIg for training"
    
    # Prepare features and target
    X = df_rhig[model.feature_names].copy()
    y = df_rhig['Personalized_RhIg_dose']
    
    # Train model
    metrics = model.train(X, y)
    
    return model, metrics


@st.cache_data
def calculate_mae():
    try:
        df_error = pd.read_csv("/Users/YogitaDamodaran/rhig_project/Dataset for error cal(GMM).csv")
    except:
        return pd.DataFrame()

    columns_to_compare = [
        ("Simulated age", "Real Age"),
        ("Simulated systolic", "Systolic BP"),
        ("Simulated diastolic", "Diastolic"),
        ("Simulated BMI", "BMI"),  
        ("Simulated proteinuria", "Proteinuria"),
        ("Simulated fmh", "Fmh"),
    ]

    results = []
    for sim, real in columns_to_compare:
        if sim in df_error.columns and real in df_error.columns:
            temp_df = df_error[[sim, real]].dropna()
            y_true = temp_df[real].values
            y_pred = temp_df[sim].values

            mae = mean_absolute_error(y_true, y_pred)
            results.append({
                "Metric": f"{sim} vs {real}",
                "MAE": round(mae, 2)
            })

    return pd.DataFrame(results)


# Generate data and train model
df = generate_data()

# Train personalized model
if XGBOOST_AVAILABLE:
    with st.spinner("Training personalized model..."):
        personalized_model, training_result = train_personalized_model(df)
else:
    personalized_model = None
    training_result = None


# Sidebar
st.sidebar.title("📋 Menu")
section = st.sidebar.radio(
    "Select Section", 
    ["📊 Overview", "🎯 Personalized Dose", "📈 Visuals", "🔬 Model Comparison", "📉 Model Error Metrics", "📥 Download"]
)


if section == "📊 Overview":
    st.markdown('<h2 class="section-title" id="overview">📋 RhIg Dose Dataset Overview</h2>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("👩‍🍼 % Needs RhIg", f"{(df['Needs_RhIg'].mean() * 100):.2f}%")
    
    if personalized_model and isinstance(training_result, dict):
        col2.metric("📊 Train MAE", f"{training_result['train_mae']:.2f} mcg")
        col3.metric("📊 Validation MAE", f"{training_result['val_mae']:.2f} mcg")
    
    st.markdown("---")

    with st.expander("📄 Full Dataset"):
        st.dataframe(df, use_container_width=True)

    with st.expander("🔢 Dataset Info"):
        st.markdown(f"**Shape:** `{df.shape}`")
        st.markdown("**Columns:**")
        st.code(df.columns.tolist())

    with st.expander("📊 Summary Statistics"):
        st.dataframe(df.describe(), use_container_width=True)


elif section == "🎯 Personalized Dose":
    st.markdown('<h2 class="section-title">🎯 Personalized RhIg Dose Prediction</h2>', unsafe_allow_html=True)
    
    if not XGBOOST_AVAILABLE:
        st.error("⚠️ XGBoost and/or SHAP not installed. Please install with: `pip install xgboost shap`")
        st.stop()
    
    if personalized_model is None:
        st.error("⚠️ Model training failed. Please check the data.")
        st.stop()
    
    st.markdown("""
    Enter patient clinical features below to receive a **personalized RhIg dose recommendation** 
    with patient-specific feature weights calculated using SHAP values.
    """)
    
    # Create input form in sidebar-style columns
    st.markdown("### 📝 Patient Clinical Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fetal_hemorrhage = st.slider(
            "Fetal Hemorrhage Volume (mL)",
            min_value=0.5,
            max_value=150.0,
            value=15.0,
            step=0.5,
        )

        previous_pregnancies = st.slider(
            "Previous Pregnancies",
            min_value=0,
            max_value=5,
            value=1
        )

        preeclampsia = st.selectbox(
            "Preeclampsia",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        bmi = st.slider(
            "BMI",
            min_value=15.0,
            max_value=40.0,
            value=24.0
        )

    # ✅ ADD HERE
        systolic_bp = st.slider("Systolic BP", 90, 180, 120)

        diastolic_bp = st.slider("Diastolic BP", 50, 120, 75)

        proteinuria = st.slider(
            "Proteinuria (mg)",
            min_value=10.0,
            max_value=2000.0,
            value=100.0
        )

        sensitization = st.selectbox(
            "Sensitization History",
            [0,1],
            format_func=lambda x: "Yes" if x==1 else "No"
        )

        coombs = st.selectbox(
            "Indirect Coombs Test",
            [0,1],
            format_func=lambda x: "Positive" if x==1 else "Negative"
        )
    
    with col2:
        placental_condition = st.selectbox(
            "Placental Condition",
            options=["Normal", "Previa", "Abruption"],
            help="Placental abnormality status"
        )
        placental_score = {"Normal": 0.0, "Previa": 0.5, "Abruption": 1.0}[placental_condition]
        
        delivery_mode = st.selectbox(
            "Delivery Mode",
            options=["Vaginal", "Cesarean"],
            help="Mode of delivery"
        )
        delivery_score = {"Vaginal": 0.0, "Cesarean": 1.0}[delivery_mode]
        
        gestational_age = st.slider(
            "Gestational Age (weeks)",
            min_value=20,
            max_value=42,
            value=38,
            help="Gestational age at delivery"
        )
    
    # Create patient feature dictionary
    patient_features = {
        'Fetal_hemorrhage_volume': fetal_hemorrhage,
        'Previous_pregnancies': previous_pregnancies,
        'Preeclampsia': float(preeclampsia),
        'Placental_condition_score': placental_score,
        'Delivery_mode_score': delivery_score,
        'BMI': bmi,
        'Gestational_age': gestational_age,
        'Systolic_BP': systolic_bp,
        'Diastolic_BP': diastolic_bp,
        'Proteinuria': proteinuria,
        'Sensitization_History': sensitization,
        'Indirect_Coombs_Test': coombs
    }
    
    # Calculate prediction
    if st.button("🔮 Calculate Personalized Dose", type="primary"):
        with st.spinner("Calculating personalized dose..."):
            result = personalized_model.predict_dose(patient_features)
        
        st.markdown("---")
        
        # Display dose with color coding
        dose = result['personalized_dose']
        if dose < 300:
            dose_class = "dose-normal"
            dose_label = "Standard Dose Range"
        elif dose < 500:
            dose_class = "dose-high"
            dose_label = "Elevated Dose"
        else:
            dose_class = "dose-very-high"
            dose_label = "High Dose"
        
        st.markdown(f"""
        <div class="dose-display {dose_class}">
            {dose} mcg
            <div style="font-size: 1rem; margin-top: 0.5rem;">{dose_label}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Confidence interval
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("95% CI Lower", f"{result['ci_lower']} mcg")
        with col2:
            st.metric("Uncertainty (±)", f"{result['uncertainty']} mcg")
        with col3:
            st.metric("95% CI Upper", f"{result['ci_upper']} mcg")
        
        st.markdown("---")
        
        
        st.markdown("---")
        
        # Patient-specific weights visualization
        st.markdown("### 🎚️ Patient-Specific Feature Weights")
        
        weights_df = pd.DataFrame({
            'Feature': list(result['weights'].keys()),
            'Personalized Weight': list(result['weights'].values()),
        })
        
        # Bar chart comparing weights
        fig, ax = plt.subplots(figsize=(10, 5), facecolor='#0d1117')
        ax.set_facecolor('#141111')
        
        x = np.arange(len(weights_df))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, weights_df['Personalized Weight'], width, 
                       label='Personalized (SHAP)', color='#4ade80', edgecolor='white') 
        
        ax.set_ylabel('Weight', color='white')
        ax.set_xlabel('Feature', color='white')
        ax.set_title('Feature Weights', color='#74c0f7')
        ax.set_xticks(x)
        ax.set_xticklabels([f.replace('_', '\n') for f in weights_df['Feature']], 
                          rotation=45, ha='right', color='white', fontsize=8)
        ax.legend(facecolor='#1e293b', edgecolor='white', labelcolor='white')
        ax.tick_params(colors='white')
        
        for spine in ax.spines.values():
            spine.set_color('white')
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # SHAP contributions
        st.markdown("### 🔍 SHAP Feature Contributions")
        st.markdown("*How much each feature contributes to the dose prediction*")
        
        shap_df = pd.DataFrame({
            'Feature': list(result['shap_values'].keys()),
            'SHAP Value': list(result['shap_values'].values())
        }).sort_values('SHAP Value', key=abs, ascending=False)
        
        fig2, ax2 = plt.subplots(figsize=(10, 5), facecolor='#0d1117')
        ax2.set_facecolor('#141111')
        
        colors = ['#4ade80' if v >= 0 else '#f87171' for v in shap_df['SHAP Value']]
        bars = ax2.barh(shap_df['Feature'], shap_df['SHAP Value'], color=colors, edgecolor='white')
        
        ax2.set_xlabel('SHAP Value (impact on dose)', color='white')
        ax2.set_title('Feature Contributions to Dose', color='#74c0f7')
        ax2.axvline(x=0, color='white', linestyle='-', linewidth=0.5)
        ax2.tick_params(colors='white')
        
        for spine in ax2.spines.values():
            spine.set_color('white')
        
        plt.tight_layout()
        st.pyplot(fig2)
        
        # Detailed weights table
        with st.expander("📋 Detailed Weight Comparison"):
            display_df = weights_df.copy()
            display_df['Personalized Weight'] = display_df['Personalized Weight'].apply(lambda x: f"{x:.3f}")
            st.dataframe(display_df, use_container_width=True)
        
        # Normalized features
        with st.expander("📊 Normalized Feature Values"):
            norm_df = pd.DataFrame({
                'Feature': list(result['normalized_features'].keys()),
                'Normalized Value (0-1)': [f"{v:.3f}" for v in result['normalized_features'].values()],
                'Original Value': [patient_features[f] for f in result['normalized_features'].keys()]
            })
            st.dataframe(norm_df, use_container_width=True)
    
    # Mathematical explanation
    with st.expander("📐 Mathematical Methodology"):
        st.markdown("""
        ### How the Personalized Model Works
        
        #### 1. XGBoost Model Training
        We train an XGBoost regression model on patient data to predict RhIg doses:
        - **Model**: XGBRegressor with 100 trees, max depth 4
        - **Target**: Personalized RhIg dose (50-700 mcg)
        - **Features**: 12 clinical variables
        
        #### 2. SHAP Value Calculation
        SHAP (SHapley Additive exPlanations) values explain how each feature contributes 
        to a specific patient's prediction:
        
        $$\\phi_i = \\text{contribution of feature } i \\text{ to this patient's prediction}$$
        
        #### 3. Softmax Weight Conversion
        We convert SHAP values to personalized weights using softmax:
        
        $$w_i = \\frac{\\exp(|\\phi_i|)}{\\sum_{j=1}^{12} \\exp(|\\phi_j|)}$$
        
        This ensures weights:
        - Sum to 1.0
        - Are always positive
        - Reflect relative feature importance for THIS patient
        
        #### 4. Personalized Dose Calculation
        
        1. **Normalize features** to [0,1] range using clinical bounds
        2. **Calculate weighted score**: $S = \\sum_{i=1}^{12} w_i \\cdot x_i^{normalized}$
        3. **Convert to dose**: $\\text{Dose} = 50 + S \\times 650$ mcg
        
        #### 5. Uncertainty Quantification
        
        - **Uncertainty** = $50 \\times (1 - \\text{confidence}) + 0.5 \\times \\text{MAE}$
        - **95% CI** = Dose ± 1.96 × Uncertainty
        
        #### Why This Matters
        Unlike fixed weights, SHAP-based weights adapt to each patient's unique profile:
        - A patient with very high hemorrhage volume will see that feature weighted more heavily
        - A patient with multiple risk factors will see those interactions reflected
        - The model learns from the data what truly drives dosing decisions
        """)


elif section == "🔬 Model Comparison":
    st.markdown('<h2 class="section-title">🔬 Model Comparison & Analysis</h2>', unsafe_allow_html=True)
    
    if not XGBOOST_AVAILABLE or personalized_model is None:
        st.error("⚠️ Personalized model not available.")
        st.stop()
    
    st.markdown("### 📊 Weight Distribution Across Patients")
    st.markdown("*How personalized weights vary across the population vs fixed weights*")
    
    # Calculate weight distribution for a sample of patients
    df_rhig = df[df['Needs_RhIg'] == 1].copy()
    sample_size = min(100, len(df_rhig))
    sample_df = df_rhig.sample(n=sample_size, random_state=42)
    
    with st.spinner("Calculating weight distributions..."):
        weight_stats = personalized_model.get_population_weight_distribution(sample_df)
    
    # Display statistics
    st.dataframe(weight_stats.round(3), use_container_width=True)
    
    # Visualization of weight distributions
    n_features = len(personalized_model.feature_names)
    ncols = 4
    nrows = int(np.ceil(n_features / ncols))

    fig, axes = plt.subplots(
    nrows, ncols,
    figsize=(14, 4 * nrows),
    facecolor='#0d1117',
    squeeze=False
)
    
    for idx, feature in enumerate(personalized_model.feature_names):
        ax = axes[idx // 4, idx % 4]
        ax.set_facecolor('#141111')
        
        # Calculate weights for all patients
        all_weights = []
        for i in range(len(sample_df)):
            patient = sample_df.iloc[i].to_dict()
            weights = personalized_model.get_patient_weights(patient)
            all_weights.append(weights[feature])
        
        ax.hist(all_weights, bins=20, color='#4ade80', edgecolor='white', alpha=0.7)
        ax.set_title(feature.replace('_', ' '), color='white', fontsize=9)
        ax.tick_params(colors='white', labelsize=7)
        
        for spine in ax.spines.values():
            spine.set_color('white')
    
    # Remove last subplot if not needed
    axes[1, 3].axis('off')
    
    fig.suptitle('Distribution of Personalized weights across patients', 
                 color='#74c0f7', fontsize=12)
    plt.tight_layout()
    st.pyplot(fig)
    
    st.markdown("---")
    

elif section == "📈 Visuals":
    st.title("📊 Data Visualizations")

    def plot_expander(title, plot_func):
        with st.expander(title):
            fig, ax = plt.subplots(facecolor="black")
            ax.xaxis.label.set_color("white")
            ax.yaxis.label.set_color("white")
            plot_func(ax)
            ax.set_facecolor("#141111")
            ax.tick_params(colors='white')
            ax.title.set_color("#74c0f7")
            st.pyplot(fig)

    def plot_hist_with_line(ax, data, bins=10, bar_color='cyan', line_color='deepskyblue', xlabel=""):
        data = data.dropna()

        if data.empty:
            ax.text(0.5, 0.5, "No data available", ha='center', va='center', color='white', fontsize=12)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{xlabel} Distribution")
            return

        counts, bin_edges = np.histogram(data, bins=bins)
        bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
    
        ax.bar(bin_centers, counts, width=(bin_edges[1] - bin_edges[0]), color=bar_color, edgecolor='black')
        ax.plot(bin_centers, counts, color=line_color, marker='o', linewidth=2)

        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        ax.set_title(f"{xlabel} Distribution")

    plot_expander("Mother's Age Distribution", lambda ax: plot_hist_with_line(ax, df['Mothers_age'], bins=10, bar_color='cyan', line_color='deepskyblue', xlabel="Mother's Age"))

    plot_expander("Gestational Age Distribution", lambda ax: plot_hist_with_line(ax, df['Gestational_age'], bins=10, bar_color='magenta', line_color='hotpink', xlabel="Gestational Age"))

    plot_expander("BMI Distribution", lambda ax: plot_hist_with_line(ax, df['BMI'], bins=10, bar_color='orange', line_color='gold', xlabel="BMI"))

    plot_expander("Fetal Hemorrhage Volume vs RhIg Dose", lambda ax: (
        setattr(ax, '_df_sorted', df[df['Needs_RhIg'] == 1].sort_values('Fetal_hemorrhage_volume')),
        sns.scatterplot(
            x='Fetal_hemorrhage_volume',
            y='RhIg_dose_approx',
            data=ax._df_sorted,
            color='lime',
            ax=ax
        ),
        ax.plot(
            ax._df_sorted['Fetal_hemorrhage_volume'],
            ax._df_sorted['RhIg_dose_approx'],
            color='deepskyblue',
            linewidth=2,
            alpha=0.7
        ),
        ax.set_xlim(0, 160),
        ax.set_ylim(0, 1600),
        ax.set_xlabel("Fetal Hemorrhage Volume (mL)", color='white'),
        ax.set_ylabel("Approx. RhIg Dose", color='white'),
        ax.set_title("Fetal Hemorrhage Volume vs RhIg Dose", color='white')
    ))

    with st.expander("Correlation Heatmap"):
        fig, ax = plt.subplots(figsize=(10, 8))
        corr = df.select_dtypes(include=np.number).drop(columns=['Preeclampsia'], errors='ignore').corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', ax=ax)
        st.pyplot(fig)


elif section == "📉 Model Error Metrics":
    st.markdown('<h2 class="section-title" id="error">📉 Model Simulation Error (MAE)</h2>', unsafe_allow_html=True)
    
    mae_df = calculate_mae()

    if mae_df.empty:
        st.warning("⚠️ Could not load error dataset. Please check the file path or data source.")
    else:
        st.dataframe(mae_df, use_container_width=True)
        st.markdown("✅ **Mean Absolute Error (MAE)** values show how close your simulated values are to real-world measurements.")

        csv = mae_df.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download MAE Report", csv, "rhig_mae_report.csv", "text/csv")
    
    # Add XGBoost model metrics
    if personalized_model and isinstance(training_result, dict):
        st.markdown("---")
        st.markdown("### 🤖 XGBoost Model Performance")
        
        col1, col2 = st.columns(2)
        col1.metric("Training MAE", f"{training_result['train_mae']:.2f} mcg")
        col2.metric("Validation MAE", f"{training_result['val_mae']:.2f} mcg")
        
        st.info(f"""
        **Model Training Details:**
        - Training samples: {training_result['n_train']}
        - Validation samples: {training_result['n_val']}
        - Model: XGBoost Regressor (100 trees, depth 4)
        """)


elif section == "📥 Download":
    st.title("📂 Download Dataset")
    buffer = BytesIO()
    df.to_excel(buffer, index=False)
    buffer.seek(0)
    st.download_button("📥 Download Excel File", data=buffer, file_name="rh_ig_data.xlsx", mime="application/vnd.ms-excel")
