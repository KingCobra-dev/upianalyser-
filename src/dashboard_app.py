import streamlit as st
import pandas as pd
import json
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
import logging
import io
import numpy as np
from datetime import datetime

# Configure logging for dashboard operations
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define directories
BRONZE_DIR = Path("data/bronze")
GOLD_DIR = Path("data/gold")

@st.cache_data
def load_data():
    """
    Load all necessary data for dashboard: gold layer (enriched transactions), rules-based alerts,
    ML anomaly alerts, and raw bronze layer data (transactions and bug logs) for audit traceability.
    Uses caching to improve performance on data reloads.
    """
    logger.info('Loading data for dashboard...')
    try:
        # Load gold data (feature-engineered for fraud analysis)
        gold_path = GOLD_DIR / "gold_transactions.parquet"
        if gold_path.exists():
            gold_df = pd.read_parquet(gold_path)
            logger.info(f'Loaded gold data: {gold_df.shape}')
        else:
            gold_df = pd.DataFrame()
            logger.warning("Gold data not found. Run ETL pipeline first.")
            st.warning("Gold data not found. Run ETL pipeline first.")
        
        # Load rules-based alerts (from rule engine)
        rules_alerts = []
        rules_path = GOLD_DIR / "alerts.json"
        if rules_path.exists():
            with open(rules_path, 'r') as f:
                rules_alerts = json.load(f)
            logger.info(f'Loaded {len(rules_alerts)} rules alerts')
        else:
            logger.info('No rules alerts file found')
        
        # Load ML anomaly alerts (from Isolation Forest model)
        ml_alerts = []
        ml_path = GOLD_DIR / "ml_alerts.json"
        if ml_path.exists():
            with open(ml_path, 'r') as f:
                ml_alerts = json.load(f)
            logger.info(f'Loaded {len(ml_alerts)} ML alerts')
        else:
            logger.info('No ML alerts file found')
        
        # Load raw bronze transaction data (synthetic UPI transactions)
        trans_path = BRONZE_DIR / "transactions.json"
        bronze_trans = pd.DataFrame()
        if trans_path.exists():
            with open(trans_path, 'r') as f:
                bronze_trans = pd.DataFrame(json.load(f))
            logger.info(f'Loaded bronze transactions: {bronze_trans.shape}')
        else:
            logger.warning('No bronze transactions file found')
        
        # Load raw bronze bug logs (system errors and anomalies)
        bug_path = BRONZE_DIR / "bugs.json"
        bronze_bugs = pd.DataFrame()
        if bug_path.exists():
            with open(bug_path, 'r') as f:
                bronze_bugs = pd.DataFrame(json.load(f))
            logger.info(f'Loaded bronze bug logs: {bronze_bugs.shape}')
        else:
            logger.warning('No bronze bug logs file found')
        
        logger.info('Data loading completed successfully')
        return gold_df, rules_alerts, ml_alerts, bronze_trans, bronze_bugs
    except Exception as e:
        logger.error(f'Data loading failed: {e}')
        raise

st.set_page_config(page_title="BigUPI AuditLens", layout="wide")
st.title("🕵️ BigUPI AuditLens: Fraud Detection & Audit Dashboard")

# Load data with caching and logging
gold_df, rules_alerts, ml_alerts, bronze_trans, bronze_bugs = load_data()

logger.info('Dashboard initialized and data loaded')

# Sidebar for navigation: Allows users to switch between different visualization views
st.sidebar.title("Navigation")
page = st.sidebar.selectbox("Choose a view:", ["Fraud Heatmap", "Alert Timeline", "Correlation Matrix", "Raw Bronze Data Inspection", "Upload & Audit"])

if page == "Fraud Heatmap":
    st.header("📍 Fraud Heatmap by Location")
    logger.info('Rendering Fraud Heatmap view')
    if not gold_df.empty:
        # Determine location column: Use 'location' if available from enrichment, else proxy with 'to_user'
        if 'location' in gold_df.columns:
            loc_col = 'location'
        else:
            loc_col = 'to_user'  # Proxy for location in case location not enriched
        
        # Create composite fraud indicator: Combine ML anomaly and rules-based flags
        gold_df['fraud'] = gold_df.get('anomaly', False) | gold_df.get('fraud_flag', False)
        fraud_by_loc = gold_df.groupby(loc_col)['fraud'].agg(['count', 'sum']).reset_index()
        fraud_by_loc['fraud_rate'] = fraud_by_loc['sum'] / fraud_by_loc['count']
        
        # Generate density heatmap: Visualizes fraud rate distribution across locations
        fig = px.density_heatmap(fraud_by_loc, x=loc_col, y='fraud_rate', 
                                 title="Fraud Density by Location",
                                 color_continuous_scale="Reds")
        st.plotly_chart(fig, use_container_width=True)
    else:
        logger.warning('No gold data for Fraud Heatmap')
        st.info("No gold data available for visualization.")

elif page == "Alert Timeline":
    st.header("⏰ Timeline of Fraud Alerts")
    logger.info('Rendering Alert Timeline view')
    all_alerts = []
    if rules_alerts:
        rules_df = pd.DataFrame(rules_alerts)
        rules_df['source'] = 'Rules-Based'  # Source label for rules engine alerts
        all_alerts.append(rules_df)
    if ml_alerts:
        ml_df = pd.DataFrame(ml_alerts)
        ml_df['source'] = 'ML Anomaly'  # Source label for ML model alerts
        all_alerts.append(ml_df)
    
    if all_alerts:
        alerts_df = pd.concat(all_alerts, ignore_index=True)
        alerts_df['timestamp'] = pd.to_datetime(alerts_df['timestamp'])  # Convert timestamps for timeline
        
        # Create timeline visualization: Shows alerts by source over time
        fig = px.timeline(alerts_df, x_start='timestamp', x_end='timestamp',
                          y='source', color='source',
                          title="Fraud Alerts Timeline")
        st.plotly_chart(fig, use_container_width=True)
    else:
        logger.info('No alerts available for timeline')
        st.info("No alerts generated yet. Run fraud detection engines.")

elif page == "Correlation Matrix":
    st.header("🔗 Correlation Matrix: Error Codes vs Fraud")
    logger.info('Rendering Correlation Matrix view')
    if not gold_df.empty and 'error_code_count' in gold_df.columns:
        # Select features for correlation analysis: Focus on fraud indicators and engineered features
        corr_features = ['error_code_count', 'geo_switch_count', 'txn_frequency']
        if 'anomaly' in gold_df.columns:
            corr_features.append('anomaly')  # ML anomaly flag
        if 'fraud_flag' in gold_df.columns:
            corr_features.append('fraud_flag')  # Rules-based fraud flag
        
        corr_df = gold_df[corr_features].corr()  # Compute correlation matrix
        
        # Generate heatmap: Visualizes relationships between features and fraud indicators
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_df, annot=True, cmap='coolwarm', center=0, ax=ax)
        st.pyplot(fig)
    else:
        logger.warning('Insufficient data for correlation matrix')
        st.info("Insufficient data for correlation analysis.")

elif page == "Raw Bronze Data Inspection":
    st.header("📋 Raw Bronze Data Inspection (Audit Traceability)")
    logger.info('Rendering Raw Bronze Data Inspection view')
    tab1, tab2 = st.tabs(["Transactions", "Bug Logs"])  # Tabs for separating transaction and bug data
    
    with tab1:
        if not bronze_trans.empty:
            st.dataframe(bronze_trans, use_container_width=True)  # Display raw transactions for audit
        else:
            logger.warning('No bronze transaction data for inspection')
            st.info("No bronze transaction data available.")
    
    with tab2:
        if not bronze_bugs.empty:
            st.dataframe(bronze_bugs, use_container_width=True)  # Display raw bug logs for system audit
        else:
            logger.warning('No bronze bug log data for inspection')
            st.info("No bronze bug log data available.")

elif page == "Upload & Audit":
    st.header("📤 Upload & Audit External Logs")
    logger.info('Rendering Upload & Audit view')
    
    st.info("Upload CSV or XLSX files containing transaction logs for fraud detection audit.")
    
    uploaded_file = st.file_uploader("Choose a CSV or XLSX file", type=["csv", "xlsx"])
    
    if uploaded_file is not None:
        try:
            # Process the uploaded file
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
                logger.info(f'Uploaded CSV file processed: {df.shape}')
            else:  # xlsx file
                df = pd.read_excel(uploaded_file)
                logger.info(f'Uploaded XLSX file processed: {df.shape}')
            
            # Display the uploaded data
            st.subheader("Uploaded Data Preview")
            st.dataframe(df.head(), use_container_width=True)
            
            # Check required columns for audit
            required_columns = ['transaction_id', 'amount', 'timestamp']
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            if missing_columns:
                st.warning(f"Missing required columns: {', '.join(missing_columns)}. "
                          f"The audit requires at minimum: {', '.join(required_columns)}")
            else:
                # Process data for audit
                st.subheader("Audit Results")
                
                # Feature engineering for audit
                with st.spinner("Auditing transactions..."):
                    # Ensure timestamp is datetime
                    if 'timestamp' in df.columns:
                        df['timestamp'] = pd.to_datetime(df['timestamp'])
                    
                    # Add basic features for anomaly detection
                    audit_df = df.copy()
                    
                    # Calculate transaction frequency by sender if available
                    if 'from_user' in audit_df.columns:
                        sender_counts = audit_df['from_user'].value_counts().to_dict()
                        audit_df['txn_frequency'] = audit_df['from_user'].map(sender_counts)
                    else:
                        # Use transaction_id prefix as a proxy for sender
                        audit_df['sender_proxy'] = audit_df['transaction_id'].astype(str).str[:5]
                        sender_counts = audit_df['sender_proxy'].value_counts().to_dict()
                        audit_df['txn_frequency'] = audit_df['sender_proxy'].map(sender_counts)
                    
                    # Calculate statistical features for amount
                    amount_mean = audit_df['amount'].mean()
                    amount_std = audit_df['amount'].std()
                    audit_df['amount_zscore'] = (audit_df['amount'] - amount_mean) / amount_std
                    
                    # Flag high value transactions (> 3 std devs)
                    audit_df['high_value_flag'] = audit_df['amount_zscore'] > 3
                    
                    # Apply Isolation Forest for anomaly detection
                    from sklearn.ensemble import IsolationForest
                    
                    # Select features for anomaly detection
                    features = ['amount', 'txn_frequency']
                    if 'error_code' in audit_df.columns:
                        # Convert error codes to numeric if present
                        audit_df['error_code_num'] = pd.factorize(audit_df['error_code'])[0]
                        features.append('error_code_num')
                    
                    # Add time-based features if timestamp available
                    if 'timestamp' in audit_df.columns:
                        audit_df['hour'] = audit_df['timestamp'].dt.hour
                        audit_df['day_of_week'] = audit_df['timestamp'].dt.dayofweek
                        features.extend(['hour', 'day_of_week'])
                    
                    # Apply Isolation Forest
                    X = audit_df[features].fillna(0)
                    model = IsolationForest(contamination=0.1, random_state=42)
                    audit_df['anomaly_score'] = model.fit_predict(X)
                    audit_df['anomaly'] = audit_df['anomaly_score'] == -1
                    
                    # Generate alerts for anomalies
                    anomalies = audit_df[audit_df['anomaly']]
                    
                    # Display audit results
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Total Transactions", len(audit_df))
                    with col2:
                        st.metric("Detected Anomalies", len(anomalies))
                    
                    # Visualize anomalies
                    if not anomalies.empty:
                        st.subheader("Anomaly Distribution")
                        fig = px.scatter(audit_df, x='amount', y='txn_frequency', 
                                         color='anomaly', title="Anomaly Detection Results",
                                         color_discrete_map={True: 'red', False: 'blue'})
                        st.plotly_chart(fig, use_container_width=True)
                        
                        st.subheader("Anomalous Transactions")
                        st.dataframe(anomalies, use_container_width=True)
                        
                        # Option to download anomaly report
                        csv = anomalies.to_csv(index=False)
                        st.download_button(
                            label="Download Anomaly Report",
                            data=csv,
                            file_name=f"anomaly_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv",
                        )
                    else:
                        st.info("No anomalies detected in the uploaded data.")
                        
        except Exception as e:
            logger.error(f'Error processing uploaded file: {e}')
            st.error(f"Error processing the uploaded file: {str(e)}")

st.sidebar.markdown("---")
st.sidebar.info("\n\nThis dashboard provides audit insights into UPI fraud patterns.")

logger.info('Dashboard rendering completed')