"""
Enhanced Streamlit dashboard for BigUPI AuditLens.
Provides comprehensive fraud detection analytics, real-time monitoring, and interactive visualizations.
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
import logging
import io
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
import time

# Import our enhanced modules
from src.config import get_config, setup_logging
from src.validation import DataValidator
from src.monitoring import run_monitoring_cycle, SystemHealthMonitor
from src.enhanced_ml_models import ModelVersionManager, ModelEvaluator

# Load configuration
config = get_config()
logger = setup_logging(config.logging, config.paths.logs_dir, 'dashboard')

# Configure Streamlit page
st.set_page_config(
    page_title=config.dashboard.title,
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize components
validator = DataValidator()
health_monitor = SystemHealthMonitor()
model_manager = ModelVersionManager()
model_evaluator = ModelEvaluator()


@st.cache_data(ttl=config.dashboard.cache_ttl)
def load_dashboard_data():
    """Load all data needed for dashboard with caching."""
    logger.info('Loading dashboard data...')
    
    try:
        data = {
            'gold_transactions': pd.DataFrame(),
            'rules_alerts': [],
            'ml_alerts': [],
            'bronze_transactions': pd.DataFrame(),
            'bronze_bugs': pd.DataFrame(),
            'monitoring_results': {},
            'model_performance': {},
            'system_health': None
        }
        
        # Load gold transactions
        gold_path = config.paths.gold_dir / 'gold_transactions.parquet'
        if gold_path.exists():
            data['gold_transactions'] = pd.read_parquet(gold_path)
            logger.info(f'Loaded {len(data["gold_transactions"])} gold transactions')
        
        # Load enhanced gold transactions with ML
        enhanced_gold_path = config.paths.gold_dir / 'gold_transactions_with_ml.parquet'
        if enhanced_gold_path.exists():
            data['gold_transactions'] = pd.read_parquet(enhanced_gold_path)
            logger.info(f'Loaded enhanced gold transactions with ML features')
        
        # Load alerts
        for alert_type, filename in [('rules_alerts', 'alerts.json'), ('ml_alerts', 'ml_alerts.json')]:
            alert_path = config.paths.gold_dir / filename
            if alert_path.exists():
                with open(alert_path, 'r') as f:
                    data[alert_type] = json.load(f)
                logger.info(f'Loaded {len(data[alert_type])} {alert_type}')
        
        # Load bronze data
        bronze_files = [
            ('bronze_transactions', 'transactions.json'),
            ('bronze_bugs', 'bugs.json')
        ]
        
        for data_type, filename in bronze_files:
            bronze_path = config.paths.bronze_dir / filename
            if bronze_path.exists():
                with open(bronze_path, 'r') as f:
                    bronze_data = json.load(f)
                    data[data_type] = pd.DataFrame(bronze_data)
                logger.info(f'Loaded {len(data[data_type])} {data_type}')
        
        # Load monitoring results
        monitoring_path = config.paths.gold_dir / 'monitoring_results.json'
        if monitoring_path.exists():
            with open(monitoring_path, 'r') as f:
                data['monitoring_results'] = json.load(f)
        
        # Load model performance
        model_report_path = config.paths.gold_dir / 'model_performance_report.json'
        if model_report_path.exists():
            with open(model_report_path, 'r') as f:
                data['model_performance'] = json.load(f)
        
        # Get current system health
        try:
            data['system_health'] = health_monitor.get_system_health()
        except Exception as e:
            logger.warning(f'Could not get system health: {e}')
        
        logger.info('Dashboard data loaded successfully')
        return data
        
    except Exception as e:
        logger.error(f'Error loading dashboard data: {e}')
        st.error(f'Error loading data: {e}')
        return {}


def render_sidebar():
    """Render enhanced sidebar with navigation and controls."""
    st.sidebar.title("🕵️ BigUPI AuditLens")
    st.sidebar.markdown("---")
    
    # Navigation
    pages = [
        "🏠 Overview",
        " Alerts Management", 
        "🧠 ML Models",
        "📈 Monitoring",
        "🔍 Data Explorer",
        "📤 Upload & Audit",
        "⚙️ System Settings"
    ]
    
    selected_page = st.sidebar.selectbox("Navigation", pages)
    
    st.sidebar.markdown("---")
    
    # Real-time controls
    st.sidebar.subheader("⚡ Real-time Controls")
    
    auto_refresh = st.sidebar.checkbox("Auto-refresh", value=False)
    if auto_refresh:
        refresh_interval = st.sidebar.slider("Refresh interval (seconds)", 30, 300, 60)
        st.sidebar.info(f"Auto-refreshing every {refresh_interval} seconds")
        time.sleep(refresh_interval)
        st.experimental_rerun()
    
    if st.sidebar.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.experimental_rerun()
    
    if st.sidebar.button("🔍 Run Health Check"):
        with st.sidebar:
            with st.spinner("Running health check..."):
                try:
                    health_metrics = health_monitor.get_system_health()
                    st.success("Health check completed")
                    st.info(f"Pipeline status: {health_metrics.pipeline_status}")
                except Exception as e:
                    st.error(f"Health check failed: {e}")
    
    st.sidebar.markdown("---")
    
    # Data filters
    st.sidebar.subheader("🔽 Data Filters")
    
    # Date range filter
    date_range = st.sidebar.date_input(
        "Date Range",
        value=[datetime.now().date() - timedelta(days=7), datetime.now().date()],
        max_value=datetime.now().date()
    )
    
    # Amount range filter
    amount_range = st.sidebar.slider(
        "Amount Range (₹)",
        min_value=0,
        max_value=100000,
        value=(0, 50000),
        step=1000
    )
    
    return selected_page, date_range, amount_range


def render_overview_page(data: Dict[str, Any]):
    """Render overview dashboard page."""
    st.title("🏠 Dashboard Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        # Show total transactions from the unfiltered dataset if available
        total_transactions = len(
            data.get('gold_transactions_original', data.get('gold_transactions', []))
        )
        st.metric("Total Transactions", f"{total_transactions:,}")
    
    with col2:
        total_alerts = len(data.get('rules_alerts', [])) + len(data.get('ml_alerts', []))
        st.metric("Total Alerts", total_alerts)
    
    with col3:
        if data.get('system_health'):
            anomaly_rate = data['system_health'].anomaly_rate * 100
            st.metric("Anomaly Rate", f"{anomaly_rate:.2f}%")
        else:
            st.metric("Anomaly Rate", "N/A")
    
    with col4:
        if data.get('system_health'):
            pipeline_status = data['system_health'].pipeline_status
            status_color = "🟢" if pipeline_status == "healthy" else "🔴"
            st.metric("Pipeline Status", f"{status_color} {pipeline_status.title()}")
        else:
            st.metric("Pipeline Status", "Unknown")
    
    # Charts row
    col1, col2 = st.columns(2)
    
    with col1:
        # Transaction volume over time
        if not data.get('gold_transactions', pd.DataFrame()).empty:
            df = data['gold_transactions'].copy()
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df['date'] = df['timestamp'].dt.date
                daily_volume = df.groupby('date').size().reset_index(name='count')
                
                fig = px.line(daily_volume, x='date', y='count',
                             title="📈 Daily Transaction Volume",
                             labels={'count': 'Transactions', 'date': 'Date'})
                fig.update_layout(height=400)
                st.plotly_chart(fig, width='stretch')
    
    with col2:
        # Alert distribution
        if data.get('rules_alerts') or data.get('ml_alerts'):
            alert_data = []
            if data.get('rules_alerts'):
                alert_data.extend([{'type': 'Rules-based', 'count': len(data['rules_alerts'])}])
            if data.get('ml_alerts'):
                alert_data.extend([{'type': 'ML Anomaly', 'count': len(data['ml_alerts'])}])
            
            if alert_data:
                fig = px.pie(alert_data, values='count', names='type',
                           title="🚨 Alert Distribution")
                fig.update_layout(height=400)
                st.plotly_chart(fig, width='stretch')
    
    # System health dashboard
    if data.get('system_health'):
        st.subheader("🏥 System Health")
        
        health = data['system_health']
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Data Freshness", 
                f"{health.data_freshness_hours:.1f} hours",
                delta=f"{'✅' if health.data_freshness_hours < 24 else '⚠️'}"
            )
        
        with col2:
            st.metric(
                "Data Quality", 
                f"{health.data_quality_score:.2f}",
                delta=f"{'✅' if health.data_quality_score > 0.8 else '⚠️'}"
            )
        
        with col3:
            st.metric(
                "Processing Time", 
                f"{health.processing_time_seconds:.1f}s"
            )


def render_alerts_page(data: Dict[str, Any]):
    """Render alerts management page."""
    st.title("🚨 Alerts Management")
    
    # Alert summary
    rules_alerts = data.get('rules_alerts', [])
    ml_alerts = data.get('ml_alerts', [])
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Rules-based Alerts", len(rules_alerts))
    
    with col2:
        st.metric("ML Anomaly Alerts", len(ml_alerts))
    
    with col3:
        total_alerts = len(rules_alerts) + len(ml_alerts)
        st.metric("Total Active Alerts", total_alerts)
    
    # Alert tables
    if rules_alerts or ml_alerts:
        tab1, tab2 = st.tabs(["Rules-based Alerts", "ML Anomaly Alerts"])
        
        with tab1:
            if rules_alerts:
                rules_df = pd.DataFrame(rules_alerts)
                st.dataframe(rules_df, width='stretch')
                
                # Download button
                csv = rules_df.to_csv(index=False)
                st.download_button(
                    "📥 Download Rules Alerts",
                    csv,
                    f"rules_alerts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    "text/csv"
                )
            else:
                st.info("No rules-based alerts found.")
        
        with tab2:
            if ml_alerts:
                ml_df = pd.DataFrame(ml_alerts)
                st.dataframe(ml_df, width='stretch')
                
                # Alert severity distribution
                if 'severity' in ml_df.columns:
                    severity_counts = ml_df['severity'].value_counts()
                    fig = px.pie(values=severity_counts.values, 
                               names=severity_counts.index,
                               title="Alert Severity Distribution")
                    st.plotly_chart(fig, width='stretch')
                
                # Download button
                csv = ml_df.to_csv(index=False)
                st.download_button(
                    "📥 Download ML Alerts",
                    csv,
                    f"ml_alerts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    "text/csv"
                )
            else:
                st.info("No ML anomaly alerts found.")
    else:
        st.info("No alerts found. System is operating normally.")


def render_ml_models_page(data: Dict[str, Any]):
    """Render ML models management page."""
    st.title("🧠 ML Models Management")
    
    # Model registry information
    try:
        models = model_manager.list_models()
        prod_model = model_manager.get_production_model()
        
        # Model overview
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Models", len(models))
        
        with col2:
            active_models = sum(1 for m in models.values() if m['status'] == 'active')
            st.metric("Active Models", active_models)
        
        with col3:
            prod_name = prod_model['name'] if prod_model else "None"
            st.metric("Production Model", prod_name)
        
        # Model details
        if models:
            st.subheader("📋 Model Registry")
            
            model_data = []
            for model_id, model_info in models.items():
                model_data.append({
                    'Model ID': model_id,
                    'Type': model_info['type'],
                    'Status': model_info['status'],
                    'Created': model_info['created_at'],
                    'Version': model_info.get('version', 'N/A'),
                    'Performance': model_info.get('metrics', {}).get('accuracy', 'N/A')
                })
            
            models_df = pd.DataFrame(model_data)
            st.dataframe(models_df, width='stretch')
        
        # Model performance
        if data.get('model_performance'):
            st.subheader("📈 Model Performance")
            
            perf_data = data['model_performance']
            
            if 'performance_summary' in perf_data:
                summary = perf_data['performance_summary']
                if 'production_model_metrics' in summary:
                    metrics = summary['production_model_metrics']
                    
                    metric_cols = st.columns(len(metrics))
                    for i, (metric_name, metric_value) in enumerate(metrics.items()):
                        with metric_cols[i]:
                            st.metric(metric_name.title(), f"{metric_value:.4f}")
        
        # Model actions
        st.subheader("⚙️ Model Actions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🔄 Retrain Models"):
                with st.spinner("Retraining models..."):
                    # This would trigger model retraining
                    st.success("Model retraining initiated")
        
        with col2:
            if st.button("📊 Generate Model Report"):
                with st.spinner("Generating report..."):
                    # This would generate a detailed model report
                    st.success("Model report generated")
    
    except Exception as e:
        st.error(f"Error loading model information: {e}")


def render_monitoring_page(data: Dict[str, Any]):
    """Render monitoring dashboard page."""
    st.title("📈 System Monitoring")
    
    monitoring_data = data.get('monitoring_results', {})
    system_health = data.get('system_health')
    
    if system_health:
        # System health metrics
        st.subheader("🏥 System Health Status")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            freshness_status = "🟢" if system_health.data_freshness_hours < 24 else "🔴"
            st.metric(
                "Data Freshness",
                f"{system_health.data_freshness_hours:.1f}h",
                delta=freshness_status
            )
        
        with col2:
            quality_status = "🟢" if system_health.data_quality_score > 0.8 else "🔴"
            st.metric(
                "Data Quality",
                f"{system_health.data_quality_score:.2f}",
                delta=quality_status
            )
        
        with col3:
            pipeline_status = system_health.pipeline_status
            status_icon = "🟢" if pipeline_status == "healthy" else "🔴"
            st.metric("Pipeline", f"{status_icon} {pipeline_status.title()}")
        
        with col4:
            anomaly_status = "🟢" if system_health.anomaly_rate < 0.1 else "🔴"
            st.metric(
                "Anomaly Rate",
                f"{system_health.anomaly_rate:.2%}",
                delta=anomaly_status
            )
    
    # Run monitoring cycle
    if st.button("🔍 Run Full Monitoring Cycle"):
        with st.spinner("Running monitoring cycle..."):
            try:
                results = run_monitoring_cycle()
                st.success("Monitoring cycle completed successfully")
                
                # Display alerts if any
                if results.get('alerts'):
                    st.warning(f"Generated {len(results['alerts'])} alerts")
                    alert_df = pd.DataFrame(results['alerts'])
                    st.dataframe(alert_df)
            except Exception as e:
                st.error(f"Monitoring cycle failed: {e}")
    
    # Historical monitoring data
    if monitoring_data:
        st.subheader("📊 Monitoring History")
        
        # Display recent monitoring results
        st.json(monitoring_data)


def render_data_explorer_page(data: Dict[str, Any]):
    """Render data explorer page."""
    st.title("🔍 Data Explorer")
    
    # Data source selection
    data_sources = {}
    
    if not data.get('gold_transactions', pd.DataFrame()).empty:
        data_sources['Gold Transactions'] = data['gold_transactions']
    
    if not data.get('bronze_transactions', pd.DataFrame()).empty:
        data_sources['Bronze Transactions'] = data['bronze_transactions']
    
    if not data.get('bronze_bugs', pd.DataFrame()).empty:
        data_sources['Bronze Bugs'] = data['bronze_bugs']
    
    if not data_sources:
        st.warning("No data available for exploration.")
        return
    
    selected_source = st.selectbox("Select Data Source", list(data_sources.keys()))
    
    if selected_source:
        df = data_sources[selected_source]
        
        # Data overview
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Rows", len(df))
        
        with col2:
            st.metric("Columns", len(df.columns))
        
        with col3:
            memory_usage = df.memory_usage(deep=True).sum() / 1024 / 1024
            st.metric("Memory Usage", f"{memory_usage:.2f} MB")
        
        # Column information
        st.subheader("📋 Column Information")
        
        col_info = []
        for col in df.columns:
            col_info.append({
                'Column': col,
                'Type': str(df[col].dtype),
                'Non-null Count': df[col].count(),
                'Null Count': df[col].isnull().sum(),
                'Unique Values': df[col].nunique()
            })
        
        col_df = pd.DataFrame(col_info)
        st.dataframe(col_df, width='stretch')
        
        # Data preview
        st.subheader("👀 Data Preview")
        st.dataframe(df.head(100), width='stretch')
        
        # Download data
        csv = df.to_csv(index=False)
        st.download_button(
            "📥 Download Full Dataset",
            csv,
            f"{selected_source.lower().replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "text/csv"
        )


def render_upload_audit_page():
    """Render upload and audit page."""
    st.title("📤 Upload & Audit")
    
    st.info("Upload external transaction data for fraud detection audit.")
    
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=['csv', 'xlsx', 'json'],
        help="Upload CSV, Excel, or JSON files containing transaction data"
    )
    
    if uploaded_file:
        try:
            # Process uploaded file
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            elif uploaded_file.name.endswith('.xlsx'):
                df = pd.read_excel(uploaded_file)
            else:  # JSON
                df = pd.read_json(uploaded_file)
            
            st.success(f"File uploaded successfully! {len(df)} records loaded.")
            
            # Data preview
            st.subheader("📋 Data Preview")
            st.dataframe(df.head(), width='stretch')
            
            # Data validation
            st.subheader("✅ Data Validation")
            
            required_cols = ['transaction_id', 'amount', 'timestamp']
            
            # Use partial matching for column validation
            missing_columns = []
            matched_columns = {}
            
            for expected_col in required_cols:
                # Find columns with partial matches
                matches = []
                
                for actual_col in df.columns:
                    expected_lower = expected_col.lower()
                    actual_lower = actual_col.lower()
                    
                    # Check substring matching in both directions
                    if (expected_lower in actual_lower or actual_lower in expected_lower):
                        matches.append((actual_col, 1.0))  # Perfect substring match
                    else:
                        # Check for word-based similarity
                        expected_words = set(expected_lower.replace('_', ' ').replace('-', ' ').split())
                        actual_words = set(actual_lower.replace('_', ' ').replace('-', ' ').split())
                        common_words = expected_words.intersection(actual_words)
                        
                        if common_words:
                            score = len(common_words) / max(len(expected_words), len(actual_words))
                            if score > 0.3:  # At least 30% word overlap
                                matches.append((actual_col, score))
                        # Also check for common synonyms/abbreviations
                        elif expected_col == 'transaction_id' and actual_lower in ['id', 'trans_id', 'txn_id', 'transaction_id']:
                            matches.append((actual_col, 0.9))
                        elif expected_col == 'amount' and actual_lower in ['money', 'value', 'amt', 'price', 'cost']:
                            matches.append((actual_col, 0.9))
                        elif expected_col == 'timestamp' and actual_lower in ['time', 'date', 'datetime', 'created_at', 'updated_at']:
                            matches.append((actual_col, 0.9))
                
                if matches:
                    # Use the best match (highest score)
                    best_match = max(matches, key=lambda x: x[1])
                    matched_columns[expected_col] = best_match[0]
                else:
                    missing_columns.append(expected_col)
            
            if missing_columns:
                st.error(f"Missing required columns (no partial matches found): {', '.join(missing_columns)}")
                st.info(f"Required columns: {', '.join(required_cols)}")
                st.info("💡 Tip: Column names can use partial matches (e.g., 'id' for 'transaction_id', 'money' for 'amount')")
            else:
                # Show successful matches
                st.success("✅ Column validation passed!")
                match_info = [f"'{expected}' → '{actual}'" for expected, actual in matched_columns.items() if expected != actual]
                if match_info:
                    st.info(f"📋 Column matches: {', '.join(match_info)}")
                
                # Validate data using basic checks
                try:
                    # Basic validation for uploaded data
                    validation_errors = []
                    
                    # Check amount is positive numeric
                    amount_col = matched_columns['amount']
                    if not pd.api.types.is_numeric_dtype(df[amount_col]):
                        validation_errors.append(f"Amount column '{amount_col}' must contain numeric values")
                    elif (df[amount_col] <= 0).any():
                        validation_errors.append("All amounts must be positive")
                    
                    # Check timestamp format
                    timestamp_col = matched_columns['timestamp']
                    try:
                        pd.to_datetime(df[timestamp_col])
                    except Exception:
                        validation_errors.append(f"Timestamp column '{timestamp_col}' contains invalid date/time values")
                    
                    # Check transaction IDs are not empty
                    txn_id_col = matched_columns['transaction_id']
                    if df[txn_id_col].isnull().any() or (df[txn_id_col].astype(str).str.strip() == '').any():
                        validation_errors.append(f"Transaction ID column '{txn_id_col}' cannot contain empty values")
                    
                    if validation_errors:
                        st.error("❌ Data validation failed!")
                        for error in validation_errors:
                            st.error(f"• {error}")
                    else:
                        st.success("✅ Data validation passed!")
                        st.info(f"Validated {len(df)} transactions successfully")
                        
                        # Run fraud detection
                        if st.button("🕵️ Run Fraud Detection"):
                            with st.spinner("Running fraud detection analysis..."):
                                try:
                                    # Import fraud detection modules
                                    from src.fraud_model_enhanced import apply_enhanced_fraud_detection
                                    
                                    # Prepare uploaded data for fraud detection
                                    # Rename columns to match expected format
                                    fraud_df = df.rename(columns={
                                        matched_columns['transaction_id']: 'txn_id',
                                        matched_columns['amount']: 'amount',
                                        matched_columns['timestamp']: 'timestamp'
                                    })
                                    
                                    # Add basic features if missing
                                    if 'txn_frequency' not in fraud_df.columns:
                                        fraud_df['txn_frequency'] = 1
                                    if 'geo_switch_count' not in fraud_df.columns:
                                        fraud_df['geo_switch_count'] = 0
                                    if 'error_code_count' not in fraud_df.columns:
                                        fraud_df['error_code_count'] = 0
                                    if 'from_user' not in fraud_df.columns:
                                        fraud_df['from_user'] = 'unknown'
                                    if 'to_user' not in fraud_df.columns:
                                        fraud_df['to_user'] = 'unknown'
                                    
                                    # Ensure timestamp is datetime
                                    fraud_df['timestamp'] = pd.to_datetime(fraud_df['timestamp'])
                                    
                                    # Run fraud detection
                                    analyzed_df, detection_stats = apply_enhanced_fraud_detection(fraud_df)
                                    
                                    # Display results
                                    st.success("🎉 Fraud detection analysis completed!")
                                    
                                    # Summary metrics
                                    col1, col2, col3, col4 = st.columns(4)
                                    
                                    with col1:
                                        st.metric("Total Transactions", f"{detection_stats['total_transactions']:,}")
                                    
                                    with col2:
                                        st.metric("Anomalies Detected", detection_stats['anomalies_detected'])
                                    
                                    with col3:
                                        st.metric("Anomaly Rate", f"{detection_stats['anomaly_rate']:.2%}")
                                    
                                    with col4:
                                        st.metric("Model Used", detection_stats['model_used'])
                                    
                                    # Fraud detection results
                                    st.subheader("🔍 Fraud Detection Results")
                                    
                                    # Anomalies table
                                    anomalies = analyzed_df[analyzed_df['ml_is_anomaly'] == True].copy()
                                    if not anomalies.empty:
                                        st.write("🚨 **Detected Anomalous Transactions:**")
                                        
                                        # Display top anomalies
                                        display_cols = ['txn_id', 'amount', 'ml_anomaly_score', 'ml_confidence']
                                        if 'from_user' in anomalies.columns:
                                            display_cols.insert(2, 'from_user')
                                        if 'to_user' in anomalies.columns:
                                            display_cols.insert(3, 'to_user')
                                        
                                        st.dataframe(anomalies[display_cols].head(20), width='stretch')
                                        
                                        # Download anomalies
                                        csv = anomalies.to_csv(index=False)
                                        st.download_button(
                                            "📥 Download Anomalies CSV",
                                            csv,
                                            f"fraud_anomalies_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                            "text/csv"
                                        )
                                    else:
                                        st.info("✅ No anomalies detected in the uploaded data.")
                                    
                                    # Score distribution visualization
                                    st.subheader("📊 Anomaly Score Distribution")
                                    
                                    fig = px.histogram(
                                        analyzed_df, 
                                        x='ml_anomaly_score',
                                        nbins=50,
                                        title="Distribution of Anomaly Scores",
                                        labels={'ml_anomaly_score': 'Anomaly Score'}
                                    )
                                    
                                    # Add threshold line
                                    threshold = np.percentile(analyzed_df['ml_anomaly_score'], 95)
                                    fig.add_vline(x=threshold, line_dash="dash", line_color="red", 
                                                annotation_text=f"95th percentile: {threshold:.3f}")
                                    
                                    st.plotly_chart(fig, width='stretch')
                                    
                                    # Confidence distribution
                                    if 'ml_confidence' in analyzed_df.columns:
                                        st.subheader("🎯 Confidence Level Distribution")
                                        
                                        confidence_counts = analyzed_df['ml_confidence'].value_counts()
                                        fig = px.pie(
                                            values=confidence_counts.values,
                                            names=confidence_counts.index,
                                            title="Anomaly Detection Confidence Levels"
                                        )
                                        st.plotly_chart(fig, width='stretch')
                                    
                                    # Detection statistics
                                    st.subheader("📈 Detection Statistics")
                                    
                                    stats_col1, stats_col2 = st.columns(2)
                                    
                                    with stats_col1:
                                        st.write("**Score Statistics:**")
                                        score_stats = detection_stats['score_statistics']
                                        st.write(f"- Min Score: {score_stats['min_score']:.4f}")
                                        st.write(f"- Max Score: {score_stats['max_score']:.4f}")
                                        st.write(f"- Mean Score: {score_stats['mean_score']:.4f}")
                                        st.write(f"- Std Score: {score_stats['std_score']:.4f}")
                                    
                                    with stats_col2:
                                        st.write("**Model Information:**")
                                        st.write(f"- Model: {detection_stats['model_used']}")
                                        st.write(f"- Features Used: {detection_stats['feature_count']}")
                                        st.write(f"- Detection Time: {detection_stats['detection_timestamp']}")
                                    
                                    # Performance metrics (if available)
                                    if 'performance' in detection_stats:
                                        st.subheader("🏆 Model Performance")
                                        perf = detection_stats['performance']
                                        st.metric("AUC Score", f"{perf['auc_score']:.4f}")
                                        
                                        # Confusion matrix
                                        if 'confusion_matrix' in perf:
                                            cm = perf['confusion_matrix']
                                            st.write("**Confusion Matrix:**")
                                            cm_df = pd.DataFrame(cm, 
                                                               columns=['Predicted Normal', 'Predicted Fraud'],
                                                               index=['Actual Normal', 'Actual Fraud'])
                                            st.dataframe(cm_df)
                                    
                                except Exception as e:
                                    st.error(f"❌ Fraud detection failed: {e}")
                                    st.error("Please ensure your data contains valid transaction information.")
                                
                except Exception as e:
                    st.error("❌ Data validation failed!")
                    st.error(f"Validation error: {e}")
        
        except Exception as e:
            st.error(f"Error processing file: {e}")


def render_settings_page():
    """Render system settings page."""
    st.title("⚙️ System Settings")
    
    # Configuration display
    st.subheader("📋 Current Configuration")
    
    config_dict = {
        'Environment': config.environment.value,
        'Debug Mode': config.debug,
        'Data Directory': str(config.paths.data_dir),
        'ML Contamination': config.ml.isolation_forest_contamination,
        'Rules High Amount Threshold': config.rules.high_amount_threshold,
        'Dashboard Port': config.dashboard.port
    }
    
    for key, value in config_dict.items():
        st.text(f"{key}: {value}")
    
    # System actions
    st.subheader("🔧 System Actions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🗑️ Clear Cache"):
            st.cache_data.clear()
            st.success("Cache cleared!")
    
    with col2:
        if st.button("📝 View Logs"):
            log_files = list(config.paths.logs_dir.glob('*.log'))
            if log_files:
                selected_log = st.selectbox("Select log file", [f.name for f in log_files])
                if selected_log:
                    log_path = config.paths.logs_dir / selected_log
                    with open(log_path, 'r') as f:
                        log_content = f.read()
                    st.text_area("Log Content", log_content, height=400)


def main():
    """Main dashboard application."""
    logger.info('Starting BigUPI AuditLens Dashboard')
    
    # Load data
    data = load_dashboard_data()
    
    # Preserve original (unfiltered) dataset for accurate total counts
    if isinstance(data.get('gold_transactions'), pd.DataFrame):
        data['gold_transactions_original'] = data['gold_transactions'].copy()
    
    # Render sidebar and get navigation
    selected_page, date_range, amount_range = render_sidebar()
    
    # Apply filters to data if available
    if not data.get('gold_transactions', pd.DataFrame()).empty:
        df = data['gold_transactions'].copy()
        
        # Apply date filter
        if 'timestamp' in df.columns and len(date_range) == 2:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            mask = (df['timestamp'].dt.date >= date_range[0]) & (df['timestamp'].dt.date <= date_range[1])
            df = df[mask]
        
        # Apply amount filter
        if 'amount' in df.columns:
            df = df[(df['amount'] >= amount_range[0]) & (df['amount'] <= amount_range[1])]
        
        data['gold_transactions'] = df
    
    # Route to appropriate page
    page_functions = {
        "🏠 Overview": render_overview_page,
        " Alerts Management": render_alerts_page,
        "🧠 ML Models": render_ml_models_page,
        "📈 Monitoring": render_monitoring_page,
        "🔍 Data Explorer": render_data_explorer_page,
        "📤 Upload & Audit": lambda _: render_upload_audit_page(),
        "⚙️ System Settings": lambda _: render_settings_page()
    }
    
    if selected_page in page_functions:
        page_functions[selected_page](data)
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666666; padding: 10px;'>
        BigUPI AuditLens v2.0 | Powered by Streamlit | 
        Made with ❤️ for fraud detection
        </div>
        """,
        unsafe_allow_html=True
    )
    
    logger.info('Dashboard rendering completed')


if __name__ == "__main__":
    main()