"""
Enhanced ML models and evaluation for BigUPI AuditLens fraud detection.
Includes multiple algorithms, hyperparameter tuning, model versioning, and comprehensive evaluation.
"""

import pandas as pd
import numpy as np
import json
import pickle
import joblib
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')

# ML libraries
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    precision_recall_curve, roc_curve, f1_score, precision_score, recall_score
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

# Plotting
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Project imports
from config import get_config, setup_logging
from validation import DataValidator
from exceptions import ModelError, ModelTrainingError, ModelPredictionError

# Configuration
config = get_config()
logger = setup_logging(config.logging, config.paths.logs_dir, 'ml_models')


class ModelVersionManager:
    """Manage model versions and metadata."""
    
    def __init__(self):
        self.registry_path = config.paths.models_dir / 'registry'
        self.registry_path.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.registry_path / 'model_metadata.json'
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict[str, Any]:
        """Load model metadata from registry."""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {'models': {}, 'current_production': None}
    
    def _save_metadata(self):
        """Save model metadata to registry."""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def register_model(self, model_name: str, model_type: str, metrics: Dict[str, Any], 
                      model_path: Path, feature_names: List[str]) -> str:
        """Register a new model version."""
        version = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_id = f"{model_name}_v{version}"
        
        self.metadata['models'][model_id] = {
            'name': model_name,
            'type': model_type,
            'version': version,
            'created_at': datetime.now().isoformat(),
            'metrics': metrics,
            'model_path': str(model_path),
            'feature_names': feature_names,
            'status': 'trained'
        }
        
        self._save_metadata()
        logger.info(f'Registered model: {model_id}')
        return model_id
    
    def promote_to_production(self, model_id: str):
        """Promote a model to production."""
        if model_id not in self.metadata['models']:
            raise ModelError(f"Model {model_id} not found in registry")
        
        self.metadata['current_production'] = model_id
        self.metadata['models'][model_id]['status'] = 'production'
        self._save_metadata()
        logger.info(f'Promoted model to production: {model_id}')
    
    def get_production_model(self) -> Optional[Dict[str, Any]]:
        """Get current production model metadata."""
        if self.metadata['current_production']:
            return self.metadata['models'][self.metadata['current_production']]
        return None
    
    def list_models(self) -> Dict[str, Any]:
        """List all registered models."""
        return self.metadata['models']


class ModelEvaluator:
    """Comprehensive model evaluation and metrics."""
    
    def __init__(self):
        self.results = {}
    
    def evaluate_anomaly_model(self, y_true: np.ndarray, y_pred: np.ndarray, 
                              y_scores: np.ndarray, model_name: str) -> Dict[str, Any]:
        """Evaluate anomaly detection model."""
        # Convert predictions to binary (1 for normal, -1 for anomaly)
        y_pred_binary = np.where(y_pred == -1, 1, 0)  # Anomaly = 1
        y_true_binary = np.where(y_true == True, 1, 0)  # Fraud = 1
        
        # Basic metrics
        precision = precision_score(y_true_binary, y_pred_binary, zero_division=0)
        recall = recall_score(y_true_binary, y_pred_binary, zero_division=0)
        f1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)
        
        # ROC AUC (using decision scores)
        try:
            roc_auc = roc_auc_score(y_true_binary, -y_scores)  # Negative scores for anomalies
        except ValueError:
            roc_auc = 0.5
        
        # Confusion matrix
        cm = confusion_matrix(y_true_binary, y_pred_binary)
        
        # Custom fraud detection metrics
        true_positives = cm[1, 1] if cm.shape == (2, 2) else 0
        false_positives = cm[0, 1] if cm.shape == (2, 2) else 0
        false_negatives = cm[1, 0] if cm.shape == (2, 2) else 0
        true_negatives = cm[0, 0] if cm.shape == (2, 2) else 0
        
        # Calculate rates
        fraud_detection_rate = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        false_positive_rate = false_positives / (false_positives + true_negatives) if (false_positives + true_negatives) > 0 else 0
        
        evaluation = {
            'model_name': model_name,
            'evaluation_timestamp': datetime.now().isoformat(),
            'metrics': {
                'precision': round(precision, 4),
                'recall': round(recall, 4),
                'f1_score': round(f1, 4),
                'roc_auc': round(roc_auc, 4),
                'fraud_detection_rate': round(fraud_detection_rate, 4),
                'false_positive_rate': round(false_positive_rate, 4)
            },
            'confusion_matrix': {
                'true_positives': int(true_positives),
                'false_positives': int(false_positives),
                'false_negatives': int(false_negatives),
                'true_negatives': int(true_negatives)
            },
            'data_stats': {
                'total_samples': len(y_true),
                'fraud_samples': int(np.sum(y_true_binary)),
                'predicted_anomalies': int(np.sum(y_pred_binary)),
                'fraud_rate': round(np.mean(y_true_binary), 4)
            }
        }
        
        self.results[model_name] = evaluation
        return evaluation
    
    def generate_evaluation_plots(self, y_true: np.ndarray, y_scores: np.ndarray, 
                                 model_name: str, output_dir: Path) -> List[Path]:
        """Generate evaluation plots."""
        output_dir.mkdir(parents=True, exist_ok=True)
        plots = []
        
        y_true_binary = np.where(y_true == True, 1, 0)
        
        # 1. ROC Curve
        try:
            fpr, tpr, _ = roc_curve(y_true_binary, -y_scores)
            auc_score = roc_auc_score(y_true_binary, -y_scores)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', 
                                   name=f'ROC Curve (AUC = {auc_score:.3f})'))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', 
                                   line=dict(dash='dash'), name='Random'))
            fig.update_layout(
                title=f'ROC Curve - {model_name}',
                xaxis_title='False Positive Rate',
                yaxis_title='True Positive Rate'
            )
            
            roc_path = output_dir / f'{model_name}_roc_curve.html'
            fig.write_html(str(roc_path))
            plots.append(roc_path)
        except Exception as e:
            logger.warning(f"Could not generate ROC curve: {e}")
        
        # 2. Precision-Recall Curve
        try:
            precision, recall, _ = precision_recall_curve(y_true_binary, -y_scores)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=recall, y=precision, mode='lines',
                                   name='Precision-Recall Curve'))
            fig.update_layout(
                title=f'Precision-Recall Curve - {model_name}',
                xaxis_title='Recall',
                yaxis_title='Precision'
            )
            
            pr_path = output_dir / f'{model_name}_precision_recall.html'
            fig.write_html(str(pr_path))
            plots.append(pr_path)
        except Exception as e:
            logger.warning(f"Could not generate PR curve: {e}")
        
        # 3. Score Distribution
        try:
            fig = go.Figure()
            fig.add_trace(go.Histogram(x=y_scores[y_true_binary == 0], 
                                     name='Normal', opacity=0.7, nbinsx=50))
            fig.add_trace(go.Histogram(x=y_scores[y_true_binary == 1], 
                                     name='Fraud', opacity=0.7, nbinsx=50))
            fig.update_layout(
                title=f'Anomaly Score Distribution - {model_name}',
                xaxis_title='Anomaly Score',
                yaxis_title='Count',
                barmode='overlay'
            )
            
            dist_path = output_dir / f'{model_name}_score_distribution.html'
            fig.write_html(str(dist_path))
            plots.append(dist_path)
        except Exception as e:
            logger.warning(f"Could not generate score distribution: {e}")
        
        return plots
    
    def compare_models(self, evaluations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compare multiple model evaluations."""
        comparison = {
            'comparison_timestamp': datetime.now().isoformat(),
            'models_compared': [eval['model_name'] for eval in evaluations],
            'metrics_comparison': {},
            'best_model': None
        }
        
        metrics = ['precision', 'recall', 'f1_score', 'roc_auc', 'fraud_detection_rate']
        
        for metric in metrics:
            comparison['metrics_comparison'][metric] = {}
            for eval in evaluations:
                model_name = eval['model_name']
                comparison['metrics_comparison'][metric][model_name] = eval['metrics'][metric]
        
        # Determine best model based on F1 score
        best_f1 = 0
        best_model = None
        for eval in evaluations:
            if eval['metrics']['f1_score'] > best_f1:
                best_f1 = eval['metrics']['f1_score']
                best_model = eval['model_name']
        
        comparison['best_model'] = best_model
        return comparison


class EnhancedFraudDetector:
    """Enhanced fraud detection with multiple ML models."""
    
    def __init__(self, config_obj=None):
        if config_obj is None:
            config_obj = config
        self.config = config_obj
        
        self.models = {}
        self.scalers = {}
        self.feature_names = []
        self.evaluator = ModelEvaluator()
        self.version_manager = ModelVersionManager()
        
        # Define model configurations
        self.model_configs = {
            'isolation_forest': {
                'class': IsolationForest,
                'params': {
                    'contamination': self.config.ml.isolation_forest_contamination,
                    'random_state': self.config.ml.isolation_forest_random_state,
                    'n_estimators': self.config.ml.isolation_forest_n_estimators,
                    'n_jobs': -1
                }
            },
            'one_class_svm': {
                'class': OneClassSVM,
                'params': {
                    'nu': 0.1,
                    'kernel': 'rbf',
                    'gamma': 'scale'
                }
            },
            'local_outlier_factor': {
                'class': LocalOutlierFactor,
                'params': {
                    'n_neighbors': 20,
                    'contamination': self.config.ml.isolation_forest_contamination,
                    'novelty': True,
                    'n_jobs': -1
                }
            }
        }
        
        # For supervised models (if we have labels)
        self.supervised_configs = {
            'random_forest': {
                'class': RandomForestClassifier,
                'params': {
                    'n_estimators': 100,
                    'random_state': self.config.ml.isolation_forest_random_state,
                    'n_jobs': -1,
                    'class_weight': 'balanced'
                }
            },
            'xgboost': {
                'class': xgb.XGBClassifier,
                'params': {
                    'n_estimators': 100,
                    'random_state': self.config.ml.isolation_forest_random_state,
                    'n_jobs': -1,
                    'scale_pos_weight': 10  # For imbalanced data
                }
            }
        }
    
    def prepare_features(self, df: pd.DataFrame, feature_columns: List[str] = None) -> pd.DataFrame:
        """Prepare features for ML models."""
        if feature_columns is None:
            feature_columns = self.config.ml.feature_columns
        
        # Ensure required columns exist
        available_features = [col for col in feature_columns if col in df.columns]
        if not available_features:
            raise ModelError(f"No required features found. Available: {list(df.columns)}")
        
        features_df = df[available_features].copy()
        
        # Handle missing values
        features_df = features_df.fillna(features_df.median())
        
        # Add additional engineered features
        if 'amount' in features_df.columns:
            features_df['amount_log'] = np.log1p(features_df['amount'])
            features_df['amount_zscore'] = (features_df['amount'] - features_df['amount'].mean()) / features_df['amount'].std()
        
        if 'txn_frequency' in features_df.columns:
            features_df['txn_frequency_log'] = np.log1p(features_df['txn_frequency'])
        
        # Store feature names
        self.feature_names = list(features_df.columns)
        
        return features_df
    
    def train_anomaly_models(self, features_df: pd.DataFrame, 
                           target_column: str = 'is_fraud') -> Dict[str, Any]:
        """Train multiple anomaly detection models."""
        logger.info('Training anomaly detection models...')
        
        results = {
            'training_timestamp': datetime.now().isoformat(),
            'feature_count': len(features_df.columns),
            'sample_count': len(features_df),
            'models_trained': [],
            'evaluations': []
        }
        
        # Prepare data
        X = features_df.drop(columns=[target_column], errors='ignore')
        y_true = features_df[target_column] if target_column in features_df.columns else None
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        self.scalers['standard'] = scaler
        
        # Train each model
        for model_name, config in self.model_configs.items():
            try:
                logger.info(f'Training {model_name}...')
                
                # Initialize model
                model = config['class'](**config['params'])
                
                # Train model
                if model_name == 'local_outlier_factor':
                    model.fit(X_scaled)
                    y_pred = model.predict(X_scaled)
                    y_scores = model.decision_function(X_scaled)
                else:
                    y_pred = model.fit_predict(X_scaled)
                    y_scores = model.decision_function(X_scaled)
                
                # Store model
                self.models[model_name] = model
                
                # Evaluate if we have true labels
                if y_true is not None:
                    evaluation = self.evaluator.evaluate_anomaly_model(
                        y_true.values, y_pred, y_scores, model_name
                    )
                    results['evaluations'].append(evaluation)
                    
                    # Generate plots
                    plots_dir = self.config.paths.gold_dir / 'model_plots'
                    plots = self.evaluator.generate_evaluation_plots(
                        y_true.values, y_scores, model_name, plots_dir
                    )
                
                # Save model
                model_path = self.config.paths.models_dir / f'{model_name}_model.pkl'
                joblib.dump(model, model_path)
                
                # Register model
                metrics = evaluation['metrics'] if y_true is not None else {}
                model_id = self.version_manager.register_model(
                    model_name, 'anomaly_detection', metrics, model_path, self.feature_names
                )
                
                results['models_trained'].append({
                    'name': model_name,
                    'model_id': model_id,
                    'model_path': str(model_path)
                })
                
                logger.info(f'Successfully trained {model_name}')
                
            except Exception as e:
                logger.error(f'Failed to train {model_name}: {e}')
                continue
        
        # Save scaler
        scaler_path = self.config.paths.models_dir / 'feature_scaler.pkl'
        joblib.dump(scaler, scaler_path)
        
        # Generate model comparison if we have evaluations
        if results['evaluations']:
            comparison = self.evaluator.compare_models(results['evaluations'])
            results['model_comparison'] = comparison
            
            # Promote best model to production
            if comparison['best_model']:
                best_model_info = next(
                    m for m in results['models_trained'] 
                    if m['name'] == comparison['best_model']
                )
                self.version_manager.promote_to_production(best_model_info['model_id'])
        
        logger.info(f'Training completed. Trained {len(results["models_trained"])} models.')
        return results
    
    def train_supervised_models(self, features_df: pd.DataFrame, 
                               target_column: str = 'is_fraud') -> Dict[str, Any]:
        """Train supervised models if labeled data is available."""
        if target_column not in features_df.columns:
            logger.warning(f'Target column {target_column} not found. Skipping supervised training.')
            return {}
        
        logger.info('Training supervised models...')
        
        X = features_df.drop(columns=[target_column])
        y = features_df[target_column].astype(int)
        
        # Check for sufficient positive samples
        fraud_count = y.sum()
        if fraud_count < 10:
            logger.warning(f'Insufficient fraud samples ({fraud_count}). Skipping supervised training.')
            return {}
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.config.ml.test_size, random_state=self.config.ml.isolation_forest_random_state,
            stratify=y
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Apply SMOTE for balancing
        smote = SMOTE(random_state=config.ml.isolation_forest_random_state)
        X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
        
        results = {
            'supervised_training_timestamp': datetime.now().isoformat(),
            'train_samples': len(X_train_balanced),
            'test_samples': len(X_test),
            'fraud_rate_original': fraud_count / len(y),
            'models_trained': [],
            'evaluations': []
        }
        
        # Train supervised models
        for model_name, config_dict in self.supervised_configs.items():
            try:
                logger.info(f'Training supervised {model_name}...')
                
                model = config_dict['class'](**config_dict['params'])
                model.fit(X_train_balanced, y_train_balanced)
                
                # Predict on test set
                y_pred = model.predict(X_test_scaled)
                y_pred_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else y_pred
                
                # Evaluate
                evaluation = self.evaluator.evaluate_anomaly_model(
                    y_test.values, np.where(y_pred == 1, -1, 1), -y_pred_proba, 
                    f'supervised_{model_name}'
                )
                results['evaluations'].append(evaluation)
                
                # Save model
                model_path = config.paths.models_dir / f'supervised_{model_name}_model.pkl'
                joblib.dump(model, model_path)
                
                results['models_trained'].append({
                    'name': f'supervised_{model_name}',
                    'model_path': str(model_path)
                })
                
                logger.info(f'Successfully trained supervised {model_name}')
                
            except Exception as e:
                logger.error(f'Failed to train supervised {model_name}: {e}')
                continue
        
        return results
    
    def predict_anomalies(self, features_df: pd.DataFrame, 
                         model_name: str = None) -> Tuple[np.ndarray, np.ndarray]:
        """Predict anomalies using trained models."""
        if model_name is None:
            # Use production model
            prod_model = self.version_manager.get_production_model()
            if prod_model:
                model_name = prod_model['name']
            else:
                model_name = 'isolation_forest'  # Default
        
        if model_name not in self.models:
            raise ModelPredictionError(f"Model {model_name} not trained or loaded")
        
        # Prepare features
        X = features_df[self.feature_names] if self.feature_names else features_df
        X = X.fillna(X.median())
        
        # Scale features
        if 'standard' in self.scalers:
            X_scaled = self.scalers['standard'].transform(X)
        else:
            X_scaled = X.values
        
        # Predict
        model = self.models[model_name]
        predictions = model.predict(X_scaled)
        scores = model.decision_function(X_scaled)
        
        return predictions, scores
    
    def load_production_model(self) -> bool:
        """Load the current production model."""
        prod_model = self.version_manager.get_production_model()
        if not prod_model:
            logger.warning("No production model found")
            return False
        
        try:
            model_path = Path(prod_model['model_path'])
            model = joblib.load(model_path)
            self.models[prod_model['name']] = model
            self.feature_names = prod_model['feature_names']
            
            # Load scaler
            scaler_path = self.config.paths.models_dir / 'feature_scaler.pkl'
            if scaler_path.exists():
                self.scalers['standard'] = joblib.load(scaler_path)
            
            logger.info(f"Loaded production model: {prod_model['name']}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load production model: {e}")
            return False
    
    def hyperparameter_tuning(self, features_df: pd.DataFrame, 
                             target_column: str = 'is_fraud') -> Dict[str, Any]:
        """Perform hyperparameter tuning for models."""
        logger.info('Starting hyperparameter tuning...')
        
        if target_column not in features_df.columns:
            logger.warning('No target column for hyperparameter tuning')
            return {}
        
        X = features_df.drop(columns=[target_column])
        y = features_df[target_column].astype(int)
        
        # Parameter grids
        param_grids = {
            'isolation_forest': {
                'contamination': [0.05, 0.1, 0.15, 0.2],
                'n_estimators': [50, 100, 200],
                'max_features': [0.5, 0.8, 1.0]
            },
            'random_forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10]
            }
        }
        
        tuning_results = {}
        
        for model_name, param_grid in param_grids.items():
            try:
                logger.info(f'Tuning {model_name}...')
                
                if model_name == 'isolation_forest':
                    model = IsolationForest(random_state=self.config.ml.isolation_forest_random_state)
                    # Custom scoring for unsupervised model
                    # Note: This is a simplified approach
                    best_score = -np.inf
                    best_params = None
                    
                    for contamination in param_grid['contamination']:
                        for n_estimators in param_grid['n_estimators']:
                            for max_features in param_grid['max_features']:
                                temp_model = IsolationForest(
                                    contamination=contamination,
                                    n_estimators=n_estimators,
                                    max_features=max_features,
                                    random_state=config.ml.isolation_forest_random_state
                                )
                                
                                # Fit and score (simplified scoring)
                                pred = temp_model.fit_predict(X)
                                scores = temp_model.decision_function(X)
                                
                                # Custom score based on fraud detection
                                score = roc_auc_score(y, -scores) if len(np.unique(y)) > 1 else 0.5
                                
                                if score > best_score:
                                    best_score = score
                                    best_params = {
                                        'contamination': contamination,
                                        'n_estimators': n_estimators,
                                        'max_features': max_features
                                    }
                    
                    tuning_results[model_name] = {
                        'best_params': best_params,
                        'best_score': best_score
                    }
                
                elif model_name == 'random_forest':
                    model = RandomForestClassifier(
                        random_state=config.ml.isolation_forest_random_state,
                        class_weight='balanced'
                    )
                    
                    grid_search = GridSearchCV(
                        model, param_grid, cv=3, scoring='f1', n_jobs=-1
                    )
                    grid_search.fit(X, y)
                    
                    tuning_results[model_name] = {
                        'best_params': grid_search.best_params_,
                        'best_score': grid_search.best_score_
                    }
                
                logger.info(f'Completed tuning for {model_name}')
                
            except Exception as e:
                logger.error(f'Hyperparameter tuning failed for {model_name}: {e}')
                continue
        
        return tuning_results


def main():
    """Main function to train and evaluate fraud detection models."""
    logger.info('Starting enhanced ML model training...')
    
    try:
        # Load gold data
        gold_path = config.paths.gold_dir / 'gold_transactions.parquet'
        if not gold_path.exists():
            raise ModelError(f"Gold data not found at {gold_path}")
        
        df = pd.read_parquet(gold_path)
        logger.info(f'Loaded {len(df)} records from gold layer')
        
        # Initialize detector
        detector = EnhancedFraudDetector()
        
        # Prepare features
        features_df = detector.prepare_features(df)
        logger.info(f'Prepared {len(features_df.columns)} features')
        
        # Train anomaly detection models
        anomaly_results = detector.train_anomaly_models(features_df)
        
        # Train supervised models if fraud labels are available
        if 'is_fraud' in features_df.columns:
            supervised_results = detector.train_supervised_models(features_df)
            
            # Hyperparameter tuning
            tuning_results = detector.hyperparameter_tuning(features_df)
            
            # Save tuning results
            tuning_path = config.paths.models_dir / 'hyperparameter_tuning_results.json'
            with open(tuning_path, 'w') as f:
                json.dump(tuning_results, f, indent=2)
        
        # Save training results
        results_path = config.paths.models_dir / 'training_results.json'
        all_results = {
            'anomaly_detection': anomaly_results,
            'supervised_learning': supervised_results if 'supervised_results' in locals() else {},
            'hyperparameter_tuning': tuning_results if 'tuning_results' in locals() else {}
        }
        
        with open(results_path, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        
        logger.info('Enhanced ML model training completed successfully')
        
    except Exception as e:
        logger.error(f'ML model training failed: {e}')
        raise ModelTrainingError(f"Training failed: {e}")


if __name__ == "__main__":
    main()