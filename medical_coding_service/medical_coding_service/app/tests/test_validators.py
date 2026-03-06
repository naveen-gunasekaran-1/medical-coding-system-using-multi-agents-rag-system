from medical_coding_service.app.validators.validators import CodeValidators, OrderFileValidator


def test_validate_icd10cm():
    assert CodeValidators.validate_icd10cm("A00")
    assert CodeValidators.validate_icd10cm("K35.80")
    assert not CodeValidators.validate_icd10cm("XXX-")


def test_validate_icd10pcs():
    assert CodeValidators.validate_icd10pcs("0DTJ4ZZ")
    assert not CodeValidators.validate_icd10pcs("A00")


def test_orderfile_validator_empty():
    # With no order files present, the engine should return order_ok False
    out = OrderFileValidator.check_order_rules(["A00", "0DTJ4ZZ"])
    assert isinstance(out, list)
