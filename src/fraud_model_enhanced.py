"""
Enhanced fraud detection model for BigUPI AuditLens.
Uses improved ML capabilities with model versioning and evaluation.
"""

import pandas as pd
import numpy as np
import json
import os
from pathlib import Path
import logging
from typing import Dict, Any, List, Tuple

# Import enhanced ML capabilities
from enhanced_ml_models import EnhancedFraudDetector, ModelVersionManager
from config import get_config, setup_logging
from validation import DataValidator
from exceptions import ModelError, ModelTrainingError, ModelPredictionError

# Load configuration
config = get_config()
logger = setup_logging(config.logging, config.paths.logs_dir, 'fraud_model')

# Initialize components
detector = EnhancedFraudDetector(config)
version_manager = ModelVersionManager()
validator = DataValidator()


def load_gold_data() -> pd.DataFrame:
    """Load feature-engineered gold data from Parquet for ML anomaly detection."""
    logger.info('Loading gold data for fraud detection...')
    
    try:
        gold_path = config.paths.gold_dir / 'gold_transactions.parquet'
        validator.validate_file_exists(gold_path)
        
        df = pd.read_parquet(gold_path)
        logger.info(f'Loaded {len(df)} records with {len(df.columns)} features')
        
        # Validate required columns
        required_columns = ['amount', 'txn_frequency', 'geo_switch_count', 'error_code_count']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ModelError(f"Missing required columns: {missing_columns}")
        
        return df
        
    except Exception as e:
        logger.error(f'Error loading gold data: {e}')
        raise ModelError(f"Failed to load gold data: {e}")


def apply_enhanced_fraud_detection(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Apply enhanced fraud detection using multiple ML models."""
    logger.info('Applying enhanced fraud detection...')
    
    try:
        # Prepare features
        features_df = detector.prepare_features(df)
        
        # Try to load existing production model first
        if detector.load_production_model():
            logger.info('Using existing production model')
        else:
            logger.info('No production model found, training new models...')
            
            # Train new models
            training_results = detector.train_anomaly_models(features_df)
            
            # If we have fraud labels, also train supervised models
            if 'is_fraud' in features_df.columns:
                supervised_results = detector.train_supervised_models(features_df)
                training_results['supervised_results'] = supervised_results
        
        # Get production model for predictions
        prod_model = version_manager.get_production_model()
        model_name = prod_model['name'] if prod_model else 'isolation_forest'
        
        # Make predictions
        predictions, scores = detector.predict_anomalies(features_df, model_name)
        
        # Add predictions to dataframe
        df['ml_anomaly_prediction'] = predictions
        df['ml_anomaly_score'] = scores
        df['ml_is_anomaly'] = predictions == -1
        
        # Calculate confidence scores
        score_percentiles = np.percentile(scores, [25, 75])
        df['ml_confidence'] = np.where(
            scores < score_percentiles[0], 'high',
            np.where(scores > score_percentiles[1], 'low', 'medium')
        )
        
        # Generate detection statistics
        anomaly_count = (predictions == -1).sum()
        total_count = len(predictions)
        anomaly_rate = anomaly_count / total_count
        
        detection_stats = {
            'model_used': model_name,
            'total_transactions': total_count,
            'anomalies_detected': int(anomaly_count),
            'anomaly_rate': round(anomaly_rate, 4),
            'detection_timestamp': pd.Timestamp.now().isoformat(),
            'feature_count': len(features_df.columns),
            'score_statistics': {
                'min_score': float(scores.min()),
                'max_score': float(scores.max()),
                'mean_score': float(scores.mean()),
                'std_score': float(scores.std())
            }
        }
        
        # If we have true fraud labels, calculate performance metrics
        if 'is_fraud' in df.columns:
            from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
            
            y_true = df['is_fraud'].astype(int)
            y_pred = (predictions == -1).astype(int)
            
            try:
                auc_score = roc_auc_score(y_true, -scores)
                detection_stats['performance'] = {
                    'auc_score': round(auc_score, 4),
                    'classification_report': classification_report(y_true, y_pred, output_dict=True),
                    'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
                }
            except Exception as e:
                logger.warning(f"Could not calculate performance metrics: {e}")
        
        logger.info(f'Fraud detection completed. Detected {anomaly_count} anomalies ({anomaly_rate:.2%})')
        
        return df, detection_stats
        
    except Exception as e:
        logger.error(f'Enhanced fraud detection failed: {e}')
        raise ModelPredictionError(f"Fraud detection failed: {e}")


def save_ml_alerts(df: pd.DataFrame, detection_stats: Dict[str, Any]) -> None:
    """Save ML-detected anomalies as alerts in JSON format for investigation and alerting."""
    logger.info('Saving ML fraud alerts...')
    
    try:
        # Filter anomalies
        anomalies_df = df[df['ml_is_anomaly'] == True].copy()
        
        if len(anomalies_df) == 0:
            logger.warning('No anomalies detected to save')
            return
        
        # Prepare alert data
        alerts = []
        for _, row in anomalies_df.iterrows():
            alert = {
                'alert_id': f"ml_alert_{row['txn_id']}",
                'txn_id': row['txn_id'],
                'amount': float(row['amount']),
                'from_user': str(row['from_user']),
                'to_user': str(row['to_user']),
                'timestamp': str(row['timestamp']),
                'anomaly_score': float(row['ml_anomaly_score']),
                'anomaly': bool(row['ml_is_anomaly']),
                'confidence': str(row['ml_confidence']),
                'model_used': detection_stats['model_used'],
                'detection_timestamp': detection_stats['detection_timestamp'],
                
                # Additional features for context
                'txn_frequency': int(row.get('txn_frequency', 0)),
                'geo_switch_count': int(row.get('geo_switch_count', 0)),
                'error_code_count': float(row.get('error_code_count', 0)),
                'hour': int(row.get('hour', 0)) if 'hour' in row else None,
                'is_suspicious_hour': bool(row.get('is_suspicious_hour', False)) if 'is_suspicious_hour' in row else None,
                
                # Alert metadata
                'alert_type': 'ml_anomaly',
                'severity': 'high' if row['ml_confidence'] == 'high' else 'medium',
                'investigation_status': 'pending'
            }
            alerts.append(alert)
        
        # Sort by anomaly score (most anomalous first)
        alerts.sort(key=lambda x: x['anomaly_score'])
        
        # Save alerts to JSON
        alerts_path = config.paths.gold_dir / 'ml_alerts.json'
        with open(alerts_path, 'w') as f:
            json.dump(alerts, f, indent=2)
        
        logger.info(f'Successfully saved {len(alerts)} ML alerts to {alerts_path}')
        
        # Save detection statistics
        stats_path = config.paths.gold_dir / 'ml_detection_stats.json'
        with open(stats_path, 'w') as f:
            json.dump(detection_stats, f, indent=2, default=str)
        
        logger.info(f'Detection statistics saved to {stats_path}')
        
        # Generate alert summary
        alert_summary = {
            'total_alerts': len(alerts),
            'high_confidence_alerts': len([a for a in alerts if a['confidence'] == 'high']),
            'medium_confidence_alerts': len([a for a in alerts if a['confidence'] == 'medium']),
            'low_confidence_alerts': len([a for a in alerts if a['confidence'] == 'low']),
            'avg_anomaly_score': float(np.mean([a['anomaly_score'] for a in alerts])),
            'suspicious_hour_alerts': len([a for a in alerts if a.get('is_suspicious_hour', False)]),
            'high_amount_alerts': len([a for a in alerts if a['amount'] > config.rules.high_amount_threshold]),
            'geo_switch_alerts': len([a for a in alerts if a['geo_switch_count'] > 0])
        }
        
        summary_path = config.paths.gold_dir / 'ml_alert_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(alert_summary, f, indent=2)
        
        logger.info(f'Alert summary: {alert_summary}')
        
    except Exception as e:
        logger.error(f'Error saving ML alerts: {e}')
        raise ModelError(f"Failed to save ML alerts: {e}")


def generate_model_report() -> Dict[str, Any]:
    """Generate comprehensive model performance report."""
    logger.info('Generating model performance report...')
    
    try:
        # Get model registry information
        models = version_manager.list_models()
        prod_model = version_manager.get_production_model()
        
        report = {
            'report_timestamp': pd.Timestamp.now().isoformat(),
            'total_models': len(models),
            'production_model': prod_model['name'] if prod_model else None,
            'model_details': {},
            'performance_summary': {}
        }
        
        # Add details for each model
        for model_id, model_info in models.items():
            report['model_details'][model_id] = {
                'type': model_info['type'],
                'created_at': model_info['created_at'],
                'status': model_info['status'],
                'metrics': model_info.get('metrics', {}),
                'feature_count': len(model_info.get('feature_names', []))
            }
        
        # Performance summary
        if prod_model and 'metrics' in prod_model:
            report['performance_summary'] = {
                'production_model_metrics': prod_model['metrics'],
                'model_version': prod_model['version'],
                'last_updated': prod_model['created_at']
            }
        
        # Save report
        report_path = config.paths.gold_dir / 'model_performance_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f'Model report saved to {report_path}')
        return report
        
    except Exception as e:
        logger.error(f'Error generating model report: {e}')
        return {}


def main():
    """Main function for enhanced fraud detection."""
    logger.info('Starting enhanced ML fraud detection...')
    
    try:
        # Load gold data
        df = load_gold_data()
        
        # Apply enhanced fraud detection
        enhanced_df, detection_stats = apply_enhanced_fraud_detection(df)
        
        # Save ML alerts
        save_ml_alerts(enhanced_df, detection_stats)
        
        # Generate model performance report
        model_report = generate_model_report()
        
        # Save enhanced dataset back to gold layer
        enhanced_path = config.paths.gold_dir / 'gold_transactions_with_ml.parquet'
        enhanced_df.to_parquet(enhanced_path, index=False)
        logger.info(f'Enhanced dataset saved to {enhanced_path}')
        
        logger.info('Enhanced ML fraud detection completed successfully.')
        
        return {
            'status': 'success',
            'detection_stats': detection_stats,
            'model_report': model_report
        }
        
    except Exception as e:
        logger.error(f'Enhanced ML fraud detection failed: {e}')
        raise ModelError(f"Fraud detection failed: {e}")


if __name__ == "__main__":
    main()