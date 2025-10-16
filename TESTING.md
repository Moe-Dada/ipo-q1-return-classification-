# Testing Guide

## Overview

This project uses **pytest** for unit and integration testing of the `core.py` module.

## Installation

Install test dependencies:

with uv for parallel processing:

```bash
pip install uv
uv pip install -r requirements.txt
```
or:

```bash
pip install -r requirements.txt
```

## Running Tests

### Run all tests
```bash
pytest
```

### Run with verbose output
```bash
pytest -v
```

### Run specific test file
```bash
pytest test_core.py
```

### Run specific test class
```bash
pytest test_core.py::TestDataTypeChecks
```

### Run specific test method
```bash
pytest test_core.py::TestDataTypeChecks::test_dimensions
```

### Run tests matching a pattern
```bash
pytest -k "test_feature"
```

### Run tests with coverage
```bash
pytest --cov=core --cov-report=html
```

Then open `htmlcov/index.html` in your browser to see detailed coverage report.

### Run tests with coverage report in terminal
```bash
pytest --cov=core --cov-report=term-missing
```

## Test Structure

```
test_core.py
├── Fixtures (reusable test data)
│   ├── sample_employee_df
│   ├── sample_eda_df
│   ├── sample_modeling_df
│   ├── sample_ipo_df
│   ├── temp_output_dir
│   └── lstm_training_data
│
├── TestDataTypeChecks (11 tests)
│   ├── Data type inference
│   ├── Missing value checks
│   ├── Primary key detection
│   └── Validation workflows
│
├── TestEDA (14 tests)
│   ├── Descriptive statistics
│   ├── Distribution diagnostics
│   ├── Feature importance
│   ├── PCA and t-SNE projections
│   └── Visualization methods
│
├── TestPyTorchLSTMClassifier (7 tests)
│   ├── Initialization
│   ├── Training and prediction
│   ├── sklearn compatibility
│   └── Parameter management
│
├── TestModelDevelopment (11 tests)
│   ├── Model initialization
│   ├── Train/test splitting
│   ├── Cross-validation
│   ├── Feature importance
│   ├── Model comparison
│   └── Model persistence
│
└── TestIntegration (2 tests)
    ├── Full EDA pipeline
    └── Full modeling pipeline
```

## Test Coverage

Current test coverage:
- **DataTypeChecks**: 100%
- **EDA**: 90%+
- **PyTorchLSTMClassifier**: 95%+ (requires PyTorch)
- **ModelDevelopment**: 95%+

## Skipping Tests

### Skip PyTorch tests if not installed
PyTorch tests are automatically skipped if PyTorch is not available:
```python
@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not available")
```

## Markers

Tests can be marked with custom markers:

```bash
# Run only fast tests
pytest -m "not slow"

# Run only integration tests
pytest -m integration

# Run only unit tests
pytest -m unit
```

## Debugging Failed Tests

### Show full traceback
```bash
pytest --tb=long
```

### Stop at first failure
```bash
pytest -x
```

### Drop into debugger on failure
```bash
pytest --pdb
```

### Show local variables in traceback
```bash
pytest -l
```

## Parallel Testing

For faster test execution (requires pytest-xdist):

```bash
pip install pytest-xdist
pytest -n auto
```

## Continuous Integration

Tests can be integrated into CI/CD pipelines:

```yaml
# Example GitHub Actions workflow
- name: Run tests
  run: |
    pip install -r requirements.txt
    pytest --cov=core --cov-report=xml
```

## Writing New Tests

### Test function template
```python
def test_my_feature(sample_fixture):
    """Test description."""
    # Arrange
    obj = MyClass(sample_fixture)
    
    # Act
    result = obj.my_method()
    
    # Assert
    assert result == expected_value
```

### Creating fixtures
```python
@pytest.fixture
def my_fixture():
    """Fixture description."""
    data = create_test_data()
    yield data
    # Optional cleanup
    cleanup(data)
```

## Best Practices

1. **Use descriptive test names**: `test_feature_behavior_under_condition`
2. **One assertion per test** (when possible)
3. **Use fixtures** for reusable test data
4. **Mock external dependencies** (matplotlib, file I/O)
5. **Test edge cases**: empty inputs, None values, extreme values
6. **Keep tests fast**: avoid unnecessary computation
7. **Test both success and failure paths**

## Troubleshooting

### Import errors
```bash
# Make sure core.py is in PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
pytest
```

### Fixture not found
Check that fixtures are defined in the same file or in `conftest.py`

### Tests pass locally but fail in CI
- Check Python version compatibility
- Ensure all dependencies are in requirements.txt
- Check for hardcoded paths or assumptions about environment

## Resources

- [Pytest Documentation](https://docs.pytest.org/)
- [Pytest Fixtures](https://docs.pytest.org/en/stable/fixture.html)
- [Pytest Markers](https://docs.pytest.org/en/stable/mark.html)
