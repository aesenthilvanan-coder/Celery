from celery.delivery.delivery_spec import delivery_spec_for_cell_type


def test_keratinocyte_spec() -> None:
    s = delivery_spec_for_cell_type("keratinocyte")
    assert s.primary_vehicle
    assert "KRT14" in s.active_targeting or "krt14" in s.active_targeting.lower()
