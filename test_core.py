"""
Unit tests for core.py module using pytest.

Tests cover:
- DataTypeChecks class
- EDA class (univariate, bivariate, PCA, t-SNE)
- PyTorchLSTMClassifier
- ModelDevelopment class
"""

import numpy as np
import pandas as pd
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch
import warnings
import pytest

# Import classes from core
from core import DataTypeChecks, EDA, ModelDevelopment, PyTorchLSTMClassifier, TORCH_AVAILABLE


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def sample_employee_df():
    """Create sample employee DataFrame for testing."""
    return pd.DataFrame({
        'id': range(1, 101),
        'age': np.random.randint(20, 70, 100),
        'salary': np.random.uniform(30000, 150000, 100),
        'department': np.random.choice(['IT', 'HR', 'Sales', 'Marketing'], 100),
        'is_manager': np.random.choice([True, False], 100),
        'hire_date': pd.date_range('2020-01-01', periods=100),
    })


@pytest.fixture
def employee_column_descriptions():
    """Column descriptions for employee data."""
    return {
        'id': 'Employee ID',
        'age': 'Employee age in years',
        'salary': 'Annual salary in USD',
        'department': 'Department name',
        'is_manager': 'Manager status',
        'hire_date': 'Date of hire',
    }


@pytest.fixture
def sample_eda_df():
    """Create sample DataFrame for EDA testing."""
    np.random.seed(42)
    return pd.DataFrame({
        'feature1': np.random.normal(50, 15, 200),
        'feature2': np.random.exponential(2, 200),  # Skewed
        'feature3': np.random.uniform(0, 100, 200),
        'category1': np.random.choice(['A', 'B', 'C'], 200),
        'category2': np.random.choice(['X', 'Y'], 200),
        'target': np.random.choice([0, 1], 200),
    })


@pytest.fixture
def temp_output_dir():
    """Create temporary directory for test outputs."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    if Path(temp_dir).exists():
        shutil.rmtree(temp_dir)


@pytest.fixture
def lstm_training_data():
    """Create sample data for LSTM training."""
    np.random.seed(42)
    X_train = np.random.randn(100, 10).astype(np.float32)
    y_train = np.random.choice([0, 1], 100).astype(np.float32)
    X_test = np.random.randn(20, 10).astype(np.float32)
    y_test = np.random.choice([0, 1], 20).astype(np.float32)
    return X_train, y_train, X_test, y_test


@pytest.fixture
def sample_modeling_df():
    """Create sample DataFrame for modeling tests."""
    np.random.seed(42)
    return pd.DataFrame({
        'feature1': np.random.normal(50, 15, 300),
        'feature2': np.random.exponential(2, 300),
        'feature3': np.random.uniform(0, 100, 300),
        'category1': np.random.choice(['A', 'B', 'C'], 300),
        'category2': np.random.choice(['X', 'Y'], 300),
        'target': np.random.choice([0, 1], 300),
    })


@pytest.fixture
def sample_ipo_df():
    """Create realistic IPO-like dataset for integration tests."""
    np.random.seed(42)
    n = 500
    return pd.DataFrame({
        'company_age': np.random.randint(1, 50, n),
        'employees': np.random.randint(10, 10000, n),
        'revenue_millions': np.random.exponential(100, n),
        'revenue_growth_rate': np.random.normal(30, 20, n),
        'ebitda_margin': np.random.normal(10, 15, n),
        'industry_sector': np.random.choice(['Tech', 'Healthcare', 'Finance', 'Retail'], n),
        'underwriter_rank': np.random.randint(1, 11, n),
        'venture_backed': np.random.choice([0, 1], n),
        'market_volatility_index': np.random.uniform(10, 40, n),
        'q1_return': np.random.choice([0, 1], n, p=[0.45, 0.55]),
    })


# ============================================================================
# DataTypeChecks Tests
# ============================================================================

class TestDataTypeChecks:
    """Test suite for DataTypeChecks class."""
    
    def test_dimensions(self, sample_employee_df):
        """Test dimensions method returns correct shape."""
        checker = DataTypeChecks(sample_employee_df)
        dims = checker.dimensions()
        assert dims['rows'] == 100
        assert dims['columns'] == 6
    
    def test_infer_column_type_numeric(self, sample_employee_df):
        """Test numeric column type inference."""
        checker = DataTypeChecks(sample_employee_df)
        assert checker.infer_column_type(sample_employee_df['age']) == 'numeric'
        assert checker.infer_column_type(sample_employee_df['salary']) == 'numeric'
    
    def test_infer_column_type_boolean(self, sample_employee_df):
        """Test boolean column type inference."""
        checker = DataTypeChecks(sample_employee_df)
        assert checker.infer_column_type(sample_employee_df['is_manager']) == 'boolean'
    
    def test_infer_column_type_datetime(self, sample_employee_df):
        """Test datetime column type inference."""
        checker = DataTypeChecks(sample_employee_df)
        assert checker.infer_column_type(sample_employee_df['hire_date']) == 'datetime'
    
    def test_infer_column_type_categorical(self, sample_employee_df):
        """Test categorical column type inference."""
        checker = DataTypeChecks(sample_employee_df, categorical_threshold=0.1)
        assert checker.infer_column_type(sample_employee_df['department']) == 'categorical'
    
    def test_data_types(self, sample_employee_df):
        """Test data_types method returns DataFrame with correct structure."""
        checker = DataTypeChecks(sample_employee_df)
        result = checker.data_types()
        assert isinstance(result, pd.DataFrame)
        assert 'pandas_dtype' in result.columns
        assert 'inferred_type' in result.columns
        assert len(result) == 6
    
    def test_feature_descriptions(self, sample_employee_df, employee_column_descriptions):
        """Test feature_descriptions method."""
        checker = DataTypeChecks(sample_employee_df, column_descriptions=employee_column_descriptions)
        result = checker.feature_descriptions()
        assert isinstance(result, pd.DataFrame)
        assert 'description' in result.columns
        assert 'missing_rate' in result.columns
        assert 'unique_count' in result.columns
    
    def test_categorical_unique_values(self, sample_employee_df):
        """Test categorical_unique_values method."""
        checker = DataTypeChecks(sample_employee_df)
        result = checker.categorical_unique_values()
        assert isinstance(result, dict)
        assert 'department' in result
        assert result['department']['n_categories'] == 4
    
    def test_primary_key_checks(self, sample_employee_df):
        """Test primary_key_checks method identifies candidate keys."""
        checker = DataTypeChecks(sample_employee_df)
        result = checker.primary_key_checks()
        assert 'candidate_primary_keys' in result
        assert 'duplicate_rows_count' in result
        assert 'id' in result['candidate_primary_keys']
        assert result['duplicate_rows_count'] == 0
    
    def test_primary_key_checks_with_duplicates(self, sample_employee_df):
        """Test primary_key_checks detects duplicates."""
        df_with_dupes = pd.concat([sample_employee_df, sample_employee_df.head(5)], ignore_index=True)
        checker = DataTypeChecks(df_with_dupes)
        result = checker.primary_key_checks()
        assert result['duplicate_rows_count'] > 0
    
    def test_validate(self, sample_employee_df, employee_column_descriptions):
        """Test validate method returns comprehensive summary."""
        checker = DataTypeChecks(sample_employee_df, column_descriptions=employee_column_descriptions)
        result = checker.validate(verbose=False)
        assert 'dimensions' in result
        assert 'data_types' in result
        assert 'features' in result
        assert 'categorical' in result
        assert 'keys' in result


# ============================================================================
# EDA Tests
# ============================================================================

class TestEDA:
    """Test suite for EDA class."""
    
    def test_missing_values_rate(self, sample_eda_df):
        """Test missing_values_rate method."""
        eda = EDA(sample_eda_df)
        result = eda.missing_values_rate()
        assert isinstance(result, pd.Series)
        assert len(result) == 6
    
    def test_missing_values_sum(self, sample_eda_df):
        """Test missing_values_sum method."""
        eda = EDA(sample_eda_df)
        result = eda.missing_values_sum()
        assert isinstance(result, pd.Series)
        assert all(result == 0)
    
    def test_describe(self, sample_eda_df):
        """Test describe method."""
        eda = EDA(sample_eda_df)
        result = eda.describe()
        assert isinstance(result, pd.DataFrame)
        assert 'feature1' in result.index
    
    def test_default_feature_lists(self, sample_eda_df):
        """Test _default_feature_lists method."""
        eda = EDA(sample_eda_df)
        result = eda._default_feature_lists()
        assert 'categorical' in result
        assert 'numeric' in result
        assert 'category1' in result['categorical']
        assert 'feature1' in result['numeric']
    
    def test_build_preprocess(self, sample_eda_df):
        """Test build_preprocess creates ColumnTransformer."""
        eda = EDA(sample_eda_df)
        transformer = eda.build_preprocess()
        assert transformer is not None
        assert hasattr(eda, 'preprocess_')
    
    def test_distribution_diagnostics(self, sample_eda_df, temp_output_dir):
        """Test distribution_diagnostics method."""
        eda = EDA(sample_eda_df)
        result = eda.distribution_diagnostics(
            target='target',
            export_csv=False,
            save_dir=temp_output_dir
        )
        assert 'summary' in result
        assert 'skewed' in result
        assert 'heavy_tailed' in result
        assert 'bimodal' in result
        assert 'outliers' in result
        assert isinstance(result['summary'], pd.DataFrame)
    
    def test_plot_top_skewed_histograms(self, sample_eda_df, temp_output_dir):
        """Test plot_top_skewed_histograms creates plots."""
        eda = EDA(sample_eda_df)
        diag = eda.distribution_diagnostics(export_csv=False)
        with patch('matplotlib.pyplot.show'):
            result = eda.plot_top_skewed_histograms(
                diag=diag,
                top_k=3,
                save_dir=temp_output_dir,
                show=False
            )
        assert isinstance(result, list)
        assert len(result) > 0
    
    def test_plot_feature_importances(self, sample_eda_df, temp_output_dir):
        """Test plot_feature_importances method."""
        eda = EDA(sample_eda_df)
        diag = eda.distribution_diagnostics(target='target', export_csv=False)
        with patch('matplotlib.pyplot.show'):
            result = eda.plot_feature_importances(
                diag=diag,
                source='model_importance',
                top_k=5,
                save_dir=temp_output_dir,
                show=False
            )
        # Result can be None if no importance available, or Series if available
        assert result is None or isinstance(result, pd.Series)
    
    def test_pca_projection(self, sample_eda_df, temp_output_dir):
        """Test PCA projection method."""
        eda = EDA(sample_eda_df)
        with patch('matplotlib.pyplot.show'):
            result = eda.pca_projection(
                target='target',
                n_components=2,
                save_dir=temp_output_dir,
                show=False
            )
        assert isinstance(result, pd.DataFrame)
        assert result.shape[1] == 3  # PC1, PC2, target
    
    def test_tsne_projection(self, sample_eda_df, temp_output_dir):
        """Test t-SNE projection method."""
        eda = EDA(sample_eda_df)
        with patch('matplotlib.pyplot.show'):
            result = eda.tsne_projection(
                target='target',
                perplexity=30.0,
                n_iter=250,  # Reduced for speed
                save_dir=temp_output_dir,
                show=False
            )
        assert isinstance(result, pd.DataFrame)
        assert result.shape[1] == 3  # tSNE1, tSNE2, target
    
    def test_plot_univariate_numeric(self, sample_eda_df, temp_output_dir):
        """Test plot_univariate_numeric method."""
        eda = EDA(sample_eda_df)
        with patch('matplotlib.pyplot.show'):
            eda.plot_univariate_numeric(
                features=['feature1', 'feature2'],
                save_dir=temp_output_dir,
                show=False
            )
        # Just check it doesn't raise an error
        assert True
    
    def test_plot_target_vs_features(self, sample_eda_df, temp_output_dir):
        """Test plot_target_vs_features method."""
        eda = EDA(sample_eda_df)
        with patch('matplotlib.pyplot.show'):
            result = eda.plot_target_vs_features(
                target='target',
                num_for_box='feature1',
                cat_for_group='category1',
                save_dir=temp_output_dir,
                show=False
            )
        assert isinstance(result, dict)
    
    def test_interactions_overview(self, sample_eda_df, temp_output_dir):
        """Test interactions_overview method."""
        eda = EDA(sample_eda_df)
        result = eda.interactions_overview(
            target='target',
            top_k_corr=5,
            save_dir=temp_output_dir
        )
        assert isinstance(result, dict)
        assert 'transform_hints' in result


# ============================================================================
# PyTorchLSTMClassifier Tests
# ============================================================================

class TestPyTorchLSTMClassifier:
    """Test suite for PyTorchLSTMClassifier."""
    
    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not available")
    def test_initialization(self):
        """Test PyTorchLSTMClassifier initialization."""
        clf = PyTorchLSTMClassifier(
            hidden_units=32,
            dropout=0.2,
            epochs=5,
            random_state=42
        )
        assert clf.hidden_units == 32
        assert clf.dropout == 0.2
        assert clf.epochs == 5
        assert clf.is_pytorch_model
        assert clf._estimator_type == "classifier"
    
    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not available")
    def test_fit(self, lstm_training_data):
        """Test fitting the LSTM classifier."""
        X_train, y_train, _, _ = lstm_training_data
        clf = PyTorchLSTMClassifier(
            hidden_units=16,
            epochs=3,
            random_state=42,
            verbose=0
        )
        clf.fit(X_train, y_train)
        
        assert clf.model_ is not None
        assert clf.device_ is not None
        assert clf.classes_ is not None
        assert clf.n_features_in_ == 10
    
    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not available")
    def test_predict_proba(self, lstm_training_data):
        """Test predict_proba method."""
        X_train, y_train, X_test, _ = lstm_training_data
        clf = PyTorchLSTMClassifier(
            hidden_units=16,
            epochs=3,
            random_state=42,
            verbose=0
        )
        clf.fit(X_train, y_train)
        proba = clf.predict_proba(X_test)
        
        assert proba.shape == (20, 2)
        assert np.all(proba >= 0)
        assert np.all(proba <= 1)
        assert np.allclose(proba.sum(axis=1), 1.0)
    
    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not available")
    def test_predict(self, lstm_training_data):
        """Test predict method."""
        X_train, y_train, X_test, _ = lstm_training_data
        clf = PyTorchLSTMClassifier(
            hidden_units=16,
            epochs=3,
            random_state=42,
            verbose=0
        )
        clf.fit(X_train, y_train)
        predictions = clf.predict(X_test)
        
        assert len(predictions) == 20
        assert np.all(np.isin(predictions, [0, 1]))
    
    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not available")
    def test_get_set_params(self):
        """Test get_params and set_params methods."""
        clf = PyTorchLSTMClassifier(hidden_units=32, epochs=10)
        params = clf.get_params()
        
        assert params['hidden_units'] == 32
        assert params['epochs'] == 10
        
        clf.set_params(hidden_units=64, epochs=20)
        assert clf.hidden_units == 64
        assert clf.epochs == 20
    
    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not available")
    def test_sklearn_compatibility(self):
        """Test sklearn compatibility attributes."""
        clf = PyTorchLSTMClassifier()
        
        # Check core sklearn estimator attributes
        assert clf._estimator_type == 'classifier'
        assert clf.is_pytorch_model
        assert hasattr(clf, 'get_params')
        assert hasattr(clf, 'set_params')
        assert hasattr(clf, 'fit')
        assert hasattr(clf, 'predict')
        assert hasattr(clf, 'predict_proba')


# ============================================================================
# ModelDevelopment Tests
# ============================================================================

class TestModelDevelopment:
    """Test suite for ModelDevelopment class."""
    
    def test_initialization(self, sample_modeling_df):
        """Test ModelDevelopment initialization."""
        md = ModelDevelopment(
            df=sample_modeling_df,
            target='target',
            test_size=0.2,
            random_state=42
        )
        
        assert md.target == 'target'
        assert md.test_size == 0.2
        assert len(md.X) == 300
        assert len(md.y) == 300
    
    def test_initialization_with_feature_subset(self, sample_modeling_df):
        """Test initialization with feature_subset parameter."""
        md = ModelDevelopment(
            df=sample_modeling_df,
            target='target',
            feature_subset=['feature1', 'feature2'],
            random_state=42
        )
        
        assert md.X.shape[1] == 2
        assert 'feature1' in md.X.columns
        assert 'feature2' in md.X.columns
    
    def test_train_test_split_data(self, sample_modeling_df):
        """Test train_test_split_data method."""
        md = ModelDevelopment(
            df=sample_modeling_df,
            target='target',
            test_size=0.2,
            random_state=42
        )
        md.train_test_split_data(stratify=True)
        
        assert md.X_train is not None
        assert md.X_test is not None
        assert md.y_train is not None
        assert md.y_test is not None
        assert md.X_train_transformed is not None
        assert md.X_test_transformed is not None
        
        # Check stratification preserved class balance
        train_balance = md.y_train.mean()
        test_balance = md.y_test.mean()
        overall_balance = sample_modeling_df['target'].mean()
        assert abs(train_balance - overall_balance) < 0.1
        assert abs(test_balance - overall_balance) < 0.1
    
    def test_define_models(self, sample_modeling_df):
        """Test define_models method."""
        md = ModelDevelopment(
            df=sample_modeling_df,
            target='target',
            random_state=42
        )
        md.train_test_split_data(stratify=True)
        models = md.define_models()
        
        assert isinstance(models, dict)
        assert 'Logistic Regression' in models
        assert 'Random Forest' in models
        assert 'Gradient Boosting' in models
        assert len(models) > 0
    
    def test_train_all_models(self, sample_modeling_df):
        """Test train_all_models method."""
        md = ModelDevelopment(
            df=sample_modeling_df,
            target='target',
            test_size=0.2,
            random_state=42
        )
        md.train_test_split_data(stratify=True)
        md.define_models()
        
        # Remove LSTM to speed up tests
        if 'LSTM Neural Network' in md.models:
            del md.models['LSTM Neural Network']
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            comparison_df = md.train_all_models(cv_folds=3)
        
        assert isinstance(comparison_df, pd.DataFrame)
        assert 'Model' in comparison_df.columns
        assert 'Test_ROC_AUC' in comparison_df.columns
        assert 'CV_ROC_AUC' in comparison_df.columns
        assert len(comparison_df) > 0
    
    def test_calculate_metrics(self, sample_modeling_df):
        """Test _calculate_metrics method."""
        md = ModelDevelopment(
            df=sample_modeling_df,
            target='target',
            random_state=42
        )
        
        y_true = np.array([0, 1, 0, 1, 1, 0])
        y_pred = np.array([0, 1, 1, 1, 0, 0])
        y_proba = np.array([0.2, 0.8, 0.6, 0.7, 0.4, 0.3])
        
        metrics = md._calculate_metrics(y_true, y_pred, y_proba, "Test")
        
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        assert 'roc_auc' in metrics
        assert 'balanced_accuracy' in metrics
    
    def test_get_feature_importance(self, sample_modeling_df, temp_output_dir):
        """Test get_feature_importance method."""
        md = ModelDevelopment(
            df=sample_modeling_df,
            target='target',
            random_state=42
        )
        md.train_test_split_data(stratify=True)
        md.define_models()
        
        # Train only Random Forest for speed
        md.models = {'Random Forest': md.models['Random Forest']}
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md.train_all_models(cv_folds=3)
        
        with patch('matplotlib.pyplot.show'):
            importance = md.get_feature_importance(
                'Random Forest',
                top_k=5,
                save_dir=temp_output_dir,
                show=False
            )
        
        assert isinstance(importance, pd.Series)
        assert len(importance) <= 5
    
    def test_get_best_model(self, sample_modeling_df):
        """Test get_best_model method."""
        md = ModelDevelopment(
            df=sample_modeling_df,
            target='target',
            random_state=42
        )
        md.train_test_split_data(stratify=True)
        md.define_models()
        
        # Remove LSTM and train minimal models
        md.models = {
            'Logistic Regression': md.models['Logistic Regression'],
            'Random Forest': md.models['Random Forest']
        }
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md.train_all_models(cv_folds=3)
        
        best_name, best_model, best_result = md.get_best_model(metric='Test_ROC_AUC')
        
        assert isinstance(best_name, str)
        assert best_model is not None
        assert isinstance(best_result, dict)
        assert 'test_metrics' in best_result
    
    def test_save_models(self, sample_modeling_df, temp_output_dir):
        """Test save_models method."""
        md = ModelDevelopment(
            df=sample_modeling_df,
            target='target',
            random_state=42
        )
        md.train_test_split_data(stratify=True)
        md.define_models()
        
        # Train minimal model
        md.models = {'Logistic Regression': md.models['Logistic Regression']}
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md.train_all_models(cv_folds=3)
        
        save_path = Path(temp_output_dir) / "models"
        md.save_models(save_dir=str(save_path))
        
        # Check files were created
        assert (save_path / "preprocessor.pkl").exists()
        assert (save_path / "logistic_regression.pkl").exists()
    
    def test_build_comparison_table(self, sample_modeling_df):
        """Test _build_comparison_table method."""
        md = ModelDevelopment(
            df=sample_modeling_df,
            target='target',
            random_state=42
        )
        md.train_test_split_data(stratify=True)
        md.define_models()
        
        md.models = {'Logistic Regression': md.models['Logistic Regression']}
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md.train_all_models(cv_folds=3)
        
        comparison_df = md._build_comparison_table()
        
        assert isinstance(comparison_df, pd.DataFrame)
        assert len(comparison_df) == 1
        assert 'Model' in comparison_df.columns
        assert 'Test_ROC_AUC' in comparison_df.columns


# ============================================================================
# Integration Tests
# ============================================================================

class TestIntegration:
    """Integration tests for full workflow."""
    
    def test_full_eda_pipeline(self, sample_ipo_df, temp_output_dir):
        """Test complete EDA workflow."""
        eda = EDA(sample_ipo_df)
        
        # Basic checks
        _ = eda.missing_values_rate()
        _ = eda.describe()
        
        # Distribution diagnostics
        diag = eda.distribution_diagnostics(
            target='q1_return',
            export_csv=False
        )
        
        assert 'summary' in diag
        assert 'importance' in diag
        
        # Dimensionality reduction
        with patch('matplotlib.pyplot.show'):
            pca_result = eda.pca_projection(
                target='q1_return',
                save_dir=temp_output_dir,
                show=False
            )
        
        assert isinstance(pca_result, pd.DataFrame)
    
    def test_full_modeling_pipeline(self, sample_ipo_df, temp_output_dir):
        """Test complete modeling workflow."""
        md = ModelDevelopment(
            df=sample_ipo_df,
            target='q1_return',
            test_size=0.2,
            random_state=42
        )
        
        # Split data
        md.train_test_split_data(stratify=True)
        
        # Define models (exclude LSTM for speed)
        md.define_models()
        if 'LSTM Neural Network' in md.models:
            del md.models['LSTM Neural Network']
        
        # Train models
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            comparison_df = md.train_all_models(cv_folds=3)
        
        # Get best model
        best_name, best_model, best_result = md.get_best_model()
        
        # Verify results
        assert best_name is not None
        assert best_result['test_metrics']['roc_auc'] > 0.4
        assert isinstance(comparison_df, pd.DataFrame)
        
        # Save models
        save_path = Path(temp_output_dir) / "models"
        md.save_models(save_dir=str(save_path))
        assert (save_path / "preprocessor.pkl").exists()
