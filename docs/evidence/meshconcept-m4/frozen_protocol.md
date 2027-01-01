# Frozen M4 Protocol

- File: `configs/meshconcept/m4_protocol_v1.json`
- Protocol id: `meshconcept-m4-v1`
- SHA-256: `cc27f1e2df9b7b297fe7501569bf27f19746c7cc717df5222267d8131692bf98`
- Schema: `meshconcept-m4-protocol-v1`
- Frozen before audit/confirmation: yes (development screening only used development seed family)
- Paired model/policy seeds: [42, 43, 44, 45, 46]
- Development seed base: `11000000`
- Audit seed base: `22000000`
- Confirmation seed bases: [33000000, 44000000]
- Scenario-suite seed counts by split: `{'audit': 166, 'confirmation_1': 166, 'confirmation_2': 166, 'development': 166}`
- Scenario spec fingerprints recorded: 664
- Resource budget: `{"max_gpu_memory_mb": null, "max_hours": 8.0, "max_parameters_per_model": 100000, "max_stage_seconds": null, "tracked_separately_from_m2": true, "tracked_separately_from_m3": true}`

Full frozen protocol, thresholds, stage counts, suite seed lists, transfer pairs and
per-seed hidden-spec fingerprints are copied to `protocol.json` in this evidence
directory and to `configs/meshconcept/m4_protocol_v1.json`.
