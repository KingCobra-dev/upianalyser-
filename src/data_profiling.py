"""
Data profiling and quality reporting for BigUPI AuditLens.
Generates comprehensive data quality reports and profiling statistics.
"""

import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

from config import get_config, setup_logging
from validation import DataQualityChecker
from exceptions import DataQualityError

# Load configuration
config = get_config()
logger = setup_logging(config.logging, config.paths.logs_dir, 'data_profiling')


class DataProfiler:
    """Comprehensive data profiling and quality analysis."""
    
    def __init__(self):
        self.quality_checker = DataQualityChecker()
        self.profile_results = {}
    
    def profile_dataset(self, df: pd.DataFrame, dataset_name: str) -> Dict[str, Any]:
        """Generate comprehensive profile for a dataset."""
        logger.info(f'Profiling dataset: {dataset_name}')
        
        profile = {
            'dataset_name': dataset_name,
            'timestamp': datetime.now().isoformat(),
            'basic_info': self._get_basic_info(df),
            'missing_values': self._analyze_missing_values(df),
            'data_types': self._analyze_data_types(df),
            'numeric_features': self._analyze_numeric_features(df),
            'categorical_features': self._analyze_categorical_features(df),
            'correlations': self._analyze_correlations(df),
            'outliers': self._detect_outliers(df),
            'duplicates': self._analyze_duplicates(df),
            'data_quality': self._assess_data_quality(df),
            'recommendations': []
        }
        
        # Generate recommendations based on analysis
        profile['recommendations'] = self._generate_recommendations(profile)
        
        self.profile_results[dataset_name] = profile
        logger.info(f'Profiling completed for {dataset_name}')
        
        return profile
    
    def _get_basic_info(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get basic dataset information."""
        return {
            'rows': len(df),
            'columns': len(df.columns),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / (1024 * 1024),
            'column_names': list(df.columns),
            'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()}
        }
    
    def _analyze_missing_values(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze missing values pattern."""
        missing_counts = df.isnull().sum()
        missing_percentages = (missing_counts / len(df)) * 100
        
        return {
            'total_missing': int(missing_counts.sum()),
            'missing_percentage': round((missing_counts.sum() / df.size) * 100, 2),
            'columns_with_missing': missing_counts[missing_counts > 0].to_dict(),
            'missing_percentages': missing_percentages[missing_percentages > 0].to_dict(),
            'complete_rows': int(len(df) - df.isnull().any(axis=1).sum()),
            'missing_patterns': self._analyze_missing_patterns(df)
        }
    
    def _analyze_missing_patterns(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze patterns in missing data."""
        # Find combinations of missing values
        missing_combinations = {}
        
        for cols in df.columns:
            if df[cols].isnull().any():
                pattern = tuple(df[df[cols].isnull()].isnull().sum().to_dict().items())
                pattern_str = str(pattern)
                if pattern_str not in missing_combinations:
                    missing_combinations[pattern_str] = 0
                missing_combinations[pattern_str] += df[cols].isnull().sum()
        
        return {
            'combinations': missing_combinations,
            'columns_always_missing_together': self._find_always_missing_together(df)
        }
    
    def _find_always_missing_together(self, df: pd.DataFrame) -> List[List[str]]:
        """Find columns that are always missing together."""
        missing_together = []
        cols_with_missing = [col for col in df.columns if df[col].isnull().any()]
        
        for i, col1 in enumerate(cols_with_missing):
            for col2 in cols_with_missing[i+1:]:
                if (df[col1].isnull() == df[col2].isnull()).all():
                    missing_together.append([col1, col2])
        
        return missing_together
    
    def _analyze_data_types(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze data types and suggest improvements."""
        type_analysis = {
            'numeric_columns': list(df.select_dtypes(include=[np.number]).columns),
            'categorical_columns': list(df.select_dtypes(include=['object', 'category']).columns),
            'datetime_columns': list(df.select_dtypes(include=['datetime64']).columns),
            'boolean_columns': list(df.select_dtypes(include=['bool']).columns),
            'type_suggestions': {}
        }
        
        # Suggest type optimizations
        for col in df.columns:
            if df[col].dtype == 'object':
                # Check if can be converted to numeric
                try:
                    pd.to_numeric(df[col], errors='raise')
                    type_analysis['type_suggestions'][col] = 'numeric'
                except:
                    # Check if can be converted to datetime
                    try:
                        pd.to_datetime(df[col], errors='raise')
                        type_analysis['type_suggestions'][col] = 'datetime'
                    except:
                        # Check if should be category
                        unique_ratio = df[col].nunique() / len(df)
                        if unique_ratio < 0.1:  # Less than 10% unique values
                            type_analysis['type_suggestions'][col] = 'category'
        
        return type_analysis
    
    def _analyze_numeric_features(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze numeric features."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return {'columns': [], 'statistics': {}}
        
        numeric_stats = {}
        for col in numeric_cols:
            series = df[col].dropna()
            
            numeric_stats[col] = {
                'count': int(len(series)),
                'mean': float(series.mean()),
                'median': float(series.median()),
                'std': float(series.std()),
                'min': float(series.min()),
                'max': float(series.max()),
                'q25': float(series.quantile(0.25)),
                'q75': float(series.quantile(0.75)),
                'skewness': float(series.skew()),
                'kurtosis': float(series.kurtosis()),
                'zeros': int((series == 0).sum()),
                'negatives': int((series < 0).sum()),
                'unique_values': int(series.nunique()),
                'outliers': self._count_outliers(series)
            }
        
        return {
            'columns': list(numeric_cols),
            'statistics': numeric_stats,
            'correlation_matrix': df[numeric_cols].corr().to_dict() if len(numeric_cols) > 1 else {}
        }
    
    def _analyze_categorical_features(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze categorical features."""
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        
        if len(categorical_cols) == 0:
            return {'columns': [], 'statistics': {}}
        
        categorical_stats = {}
        for col in categorical_cols:
            series = df[col].dropna()
            value_counts = series.value_counts()
            
            categorical_stats[col] = {
                'count': int(len(series)),
                'unique_values': int(series.nunique()),
                'most_frequent': str(value_counts.index[0]) if len(value_counts) > 0 else None,
                'most_frequent_count': int(value_counts.iloc[0]) if len(value_counts) > 0 else 0,
                'least_frequent': str(value_counts.index[-1]) if len(value_counts) > 0 else None,
                'least_frequent_count': int(value_counts.iloc[-1]) if len(value_counts) > 0 else 0,
                'cardinality_ratio': round(series.nunique() / len(series), 4),
                'top_values': value_counts.head(10).to_dict(),
                'empty_strings': int((series == '').sum()),
                'whitespace_only': int(series.str.strip().eq('').sum()) if series.dtype == 'object' else 0
            }
        
        return {
            'columns': list(categorical_cols),
            'statistics': categorical_stats
        }
    
    def _analyze_correlations(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze feature correlations."""
        numeric_df = df.select_dtypes(include=[np.number])
        
        if len(numeric_df.columns) < 2:
            return {'high_correlations': [], 'correlation_matrix': {}}
        
        corr_matrix = numeric_df.corr()
        
        # Find high correlations (excluding diagonal)
        high_correlations = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_value = corr_matrix.iloc[i, j]
                if abs(corr_value) > 0.7:  # High correlation threshold
                    high_correlations.append({
                        'feature1': corr_matrix.columns[i],
                        'feature2': corr_matrix.columns[j],
                        'correlation': round(corr_value, 4)
                    })
        
        return {
            'high_correlations': high_correlations,
            'correlation_matrix': corr_matrix.to_dict()
        }
    
    def _detect_outliers(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Detect outliers in numeric features."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outlier_info = {}
        
        for col in numeric_cols:
            series = df[col].dropna()
            outliers_iqr = self.quality_checker._detect_outliers(series, method='iqr')
            outliers_zscore = self.quality_checker._detect_outliers(series, method='zscore')
            
            outlier_info[col] = {
                'iqr_outliers': int(len(outliers_iqr)),
                'zscore_outliers': int(len(outliers_zscore)),
                'iqr_percentage': round((len(outliers_iqr) / len(series)) * 100, 2),
                'zscore_percentage': round((len(outliers_zscore) / len(series)) * 100, 2)
            }
        
        return outlier_info
    
    def _count_outliers(self, series: pd.Series) -> Dict[str, int]:
        """Count outliers using different methods."""
        outliers_iqr = self.quality_checker._detect_outliers(series, method='iqr')
        outliers_zscore = self.quality_checker._detect_outliers(series, method='zscore')
        
        return {
            'iqr_method': len(outliers_iqr),
            'zscore_method': len(outliers_zscore)
        }
    
    def _analyze_duplicates(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze duplicate records."""
        duplicate_info = {
            'total_duplicates': int(df.duplicated().sum()),
            'duplicate_percentage': round((df.duplicated().sum() / len(df)) * 100, 2),
            'unique_rows': int(len(df) - df.duplicated().sum()),
            'column_duplicates': {}
        }
        
        # Check duplicates for each column
        for col in df.columns:
            col_duplicates = df[col].duplicated().sum()
            duplicate_info['column_duplicates'][col] = {
                'count': int(col_duplicates),
                'percentage': round((col_duplicates / len(df)) * 100, 2)
            }
        
        return duplicate_info
    
    def _assess_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Assess overall data quality."""
        quality_rules = {
            'max_missing_percent': 5,
            'max_duplicates': 1,
            'max_outlier_percent': 0.1
        }
        
        quality_report = self.quality_checker.check_data_quality(df, quality_rules)
        
        return {
            'quality_score': quality_report['quality_score'],
            'issues': quality_report['issues'],
            'missing_values_score': max(0, 100 - quality_report['missing_values'].get('percentage', 0) * 2),
            'duplicates_score': max(0, 100 - quality_report['duplicates'].get('percentage', 0) * 10),
            'outliers_score': 100  # Placeholder - would need more sophisticated scoring
        }
    
    def _generate_recommendations(self, profile: Dict[str, Any]) -> List[str]:
        """Generate data quality recommendations."""
        recommendations = []
        
        # Missing values recommendations
        missing_info = profile['missing_values']
        if missing_info['missing_percentage'] > 5:
            recommendations.append(f"High missing values ({missing_info['missing_percentage']:.1f}%) - consider imputation or removal")
        
        # Duplicate recommendations
        duplicate_info = profile['duplicates']
        if duplicate_info['duplicate_percentage'] > 1:
            recommendations.append(f"Duplicate records found ({duplicate_info['duplicate_percentage']:.1f}%) - consider deduplication")
        
        # Data type recommendations
        type_suggestions = profile['data_types']['type_suggestions']
        if type_suggestions:
            recommendations.append(f"Consider optimizing data types: {type_suggestions}")
        
        # Correlation recommendations
        high_correlations = profile['correlations']['high_correlations']
        if high_correlations:
            recommendations.append(f"High correlations detected - consider feature selection or dimensionality reduction")
        
        # Outlier recommendations
        outlier_info = profile['outliers']
        high_outlier_cols = [col for col, info in outlier_info.items() 
                           if info.get('iqr_percentage', 0) > 10]
        if high_outlier_cols:
            recommendations.append(f"High outlier rates in columns: {high_outlier_cols}")
        
        return recommendations
    
    def generate_visual_report(self, df: pd.DataFrame, dataset_name: str, 
                             output_dir: Optional[Path] = None) -> Path:
        """Generate visual data profiling report."""
        if output_dir is None:
            output_dir = config.paths.gold_dir / 'reports'
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f'Generating visual report for {dataset_name}')
        
        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=[
                'Missing Values by Column',
                'Data Type Distribution',
                'Numeric Features Distribution',
                'Correlation Heatmap',
                'Outliers by Feature',
                'Duplicate Analysis'
            ],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # 1. Missing values plot
        missing_data = df.isnull().sum()
        missing_data = missing_data[missing_data > 0].sort_values(ascending=True)
        
        if len(missing_data) > 0:
            fig.add_trace(
                go.Bar(x=missing_data.values, y=missing_data.index, orientation='h',
                       name='Missing Values'),
                row=1, col=1
            )
        
        # 2. Data type distribution
        dtype_counts = df.dtypes.value_counts()
        fig.add_trace(
            go.Pie(labels=dtype_counts.index.astype(str), values=dtype_counts.values,
                   name='Data Types'),
            row=1, col=2
        )
        
        # 3. Numeric features distribution
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            for i, col in enumerate(numeric_cols[:3]):  # Show first 3 numeric columns
                fig.add_trace(
                    go.Histogram(x=df[col].dropna(), name=col, opacity=0.7),
                    row=2, col=1
                )
        
        # 4. Correlation heatmap
        if len(numeric_cols) > 1:
            corr_matrix = df[numeric_cols].corr()
            fig.add_trace(
                go.Heatmap(z=corr_matrix.values, x=corr_matrix.columns, 
                          y=corr_matrix.index, colorscale='RdBu'),
                row=2, col=2
            )
        
        # 5. Outliers by feature
        outlier_counts = []
        outlier_cols = []
        for col in numeric_cols:
            outliers = self.quality_checker._detect_outliers(df[col].dropna())
            outlier_counts.append(len(outliers))
            outlier_cols.append(col)
        
        if outlier_counts:
            fig.add_trace(
                go.Bar(x=outlier_cols, y=outlier_counts, name='Outlier Count'),
                row=3, col=1
            )
        
        # 6. Duplicate analysis
        duplicate_by_col = []
        for col in df.columns[:10]:  # First 10 columns
            duplicate_by_col.append(df[col].duplicated().sum())
        
        fig.add_trace(
            go.Bar(x=list(df.columns[:10]), y=duplicate_by_col, name='Duplicates'),
            row=3, col=2
        )
        
        # Update layout
        fig.update_layout(
            height=1200,
            title_text=f"Data Profiling Report: {dataset_name}",
            showlegend=False
        )
        
        # Save the report
        report_path = output_dir / f'{dataset_name}_profiling_report.html'
        fig.write_html(str(report_path))
        
        logger.info(f'Visual report saved to {report_path}')
        return report_path
    
    def save_profile_report(self, profile: Dict[str, Any], output_path: Path) -> None:
        """Save profile report to JSON file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert numpy types to native Python types for JSON serialization
        def convert_numpy_types(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            return obj
        
        clean_profile = convert_numpy_types(profile)
        
        with open(output_path, 'w') as f:
            json.dump(clean_profile, f, indent=2)
        
        logger.info(f'Profile report saved to {output_path}')
    
    def compare_datasets(self, profiles: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compare multiple dataset profiles."""
        if len(profiles) < 2:
            raise ValueError("Need at least 2 profiles to compare")
        
        comparison = {
            'datasets': [p['dataset_name'] for p in profiles],
            'comparison_timestamp': datetime.now().isoformat(),
            'basic_comparison': {},
            'quality_comparison': {},
            'schema_comparison': {},
            'recommendations': []
        }
        
        # Basic comparison
        for profile in profiles:
            name = profile['dataset_name']
            comparison['basic_comparison'][name] = {
                'rows': profile['basic_info']['rows'],
                'columns': profile['basic_info']['columns'],
                'memory_mb': profile['basic_info']['memory_usage_mb'],
                'quality_score': profile['data_quality']['quality_score']
            }
        
        # Quality comparison
        for profile in profiles:
            name = profile['dataset_name']
            comparison['quality_comparison'][name] = {
                'missing_percentage': profile['missing_values']['missing_percentage'],
                'duplicate_percentage': profile['duplicates']['duplicate_percentage'],
                'quality_score': profile['data_quality']['quality_score']
            }
        
        # Schema comparison
        all_columns = set()
        for profile in profiles:
            all_columns.update(profile['basic_info']['column_names'])
        
        schema_comparison = {}
        for col in all_columns:
            schema_comparison[col] = {}
            for profile in profiles:
                name = profile['dataset_name']
                if col in profile['basic_info']['column_names']:
                    schema_comparison[col][name] = profile['basic_info']['dtypes'][col]
                else:
                    schema_comparison[col][name] = 'missing'
        
        comparison['schema_comparison'] = schema_comparison
        
        return comparison


def main():
    """Main function to run data profiling on all available datasets."""
    logger.info('Starting comprehensive data profiling...')
    
    profiler = DataProfiler()
    
    # Profile bronze layer
    bronze_transactions_path = config.paths.bronze_dir / 'transactions.json'
    if bronze_transactions_path.exists():
        with open(bronze_transactions_path, 'r') as f:
            transactions_data = json.load(f)
        bronze_df = pd.DataFrame(transactions_data)
        bronze_profile = profiler.profile_dataset(bronze_df, 'bronze_transactions')
        
        # Save profile report
        bronze_report_path = config.paths.gold_dir / 'reports' / 'bronze_transactions_profile.json'
        profiler.save_profile_report(bronze_profile, bronze_report_path)
        
        # Generate visual report
        profiler.generate_visual_report(bronze_df, 'bronze_transactions')
    
    # Profile silver layer
    silver_transactions_path = config.paths.silver_dir / 'transactions.parquet'
    if silver_transactions_path.exists():
        silver_df = pd.read_parquet(silver_transactions_path)
        silver_profile = profiler.profile_dataset(silver_df, 'silver_transactions')
        
        # Save profile report
        silver_report_path = config.paths.gold_dir / 'reports' / 'silver_transactions_profile.json'
        profiler.save_profile_report(silver_profile, silver_report_path)
        
        # Generate visual report
        profiler.generate_visual_report(silver_df, 'silver_transactions')
    
    # Profile gold layer
    gold_transactions_path = config.paths.gold_dir / 'gold_transactions.parquet'
    if gold_transactions_path.exists():
        gold_df = pd.read_parquet(gold_transactions_path)
        gold_profile = profiler.profile_dataset(gold_df, 'gold_transactions')
        
        # Save profile report
        gold_report_path = config.paths.gold_dir / 'reports' / 'gold_transactions_profile.json'
        profiler.save_profile_report(gold_profile, gold_report_path)
        
        # Generate visual report
        profiler.generate_visual_report(gold_df, 'gold_transactions')
    
    # Generate comparison report if multiple profiles exist
    if len(profiler.profile_results) > 1:
        comparison = profiler.compare_datasets(list(profiler.profile_results.values()))
        comparison_path = config.paths.gold_dir / 'reports' / 'dataset_comparison.json'
        
        with open(comparison_path, 'w') as f:
            json.dump(comparison, f, indent=2)
        
        logger.info(f'Dataset comparison saved to {comparison_path}')
    
    logger.info('Data profiling completed successfully')


if __name__ == "__main__":
    main()