from seedcode.experiments.nature.controls import (
    ARMS, _build_tasks, build_protocol,
)


def test_nature_protocol_is_predeclared_and_tasks_are_disjoint():
    protocol = build_protocol()
    assert protocol["frozen_before_run"] is True
    assert protocol["training"]["phase_a_updates"] == protocol["training"]["phase_b_updates"] == 400
    assert set(protocol["arms"]) == set(ARMS)
    assert protocol["success_criteria"]["retention_gain_absolute_min"] == 0.10
    assert protocol["success_criteria"]["acquisition_loss_absolute_max"] == 0.05
    train_a, dev_a, train_b, dev_b = _build_tasks(protocol)
    assert train_a and dev_a and train_b and dev_b
    train_prompts = {t.prompt for t in train_a + train_b}
    dev_prompts = {t.prompt for t in dev_a + dev_b}
    assert train_prompts.isdisjoint(dev_prompts)
