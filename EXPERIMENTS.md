# Experiments

| run | primary | mean_rmse | per_dataset |
|---|---|---|---|
| mean_predictor | 0.8511 | 1.6850 | see outputs/baselines/mean.json |
| char_hash_ridge | 0.8596 | 1.5886 | see outputs/baselines/ridge.json |
| per_dataset_xlmr | 0.8780 | 1.3798 | {"eng_laptop": 1.3775, "eng_restaurant": 1.48, "jpn_finance": 1.4277, "jpn_hotel": 1.335, "rus_restaurant": 1.6121, "tat_restaurant": 2.0293, "ukr_restaurant": 1.72, "zho_finance": 0.8053, "zho_laptop": 1.0536, "zho_restaurant": 0.9573} |
| shared_xlmr_noprefix | 0.9022 | 1.1065 | {"eng_laptop": 1.1098, "eng_restaurant": 1.0283, "jpn_finance": 1.055, "jpn_hotel": 1.0471, "rus_restaurant": 1.309, "tat_restaurant": 1.9094, "ukr_restaurant": 1.376, "zho_finance": 0.5737, "zho_laptop": 0.8697, "zho_restaurant": 0.7869} |
| shared_xlmr_prefix | 0.9004 | 1.1271 | {"eng_laptop": 1.0661, "eng_restaurant": 1.2196, "jpn_finance": 1.001, "jpn_hotel": 1.0669, "rus_restaurant": 1.3953, "tat_restaurant": 1.7112, "ukr_restaurant": 1.4314, "zho_finance": 0.6499, "zho_laptop": 0.9119, "zho_restaurant": 0.8175} |
| language_groups_prefix | 0.8885 | 1.2611 | {"eng_laptop": 1.1502, "eng_restaurant": 1.0637, "jpn_finance": 1.2188, "jpn_hotel": 1.0989, "rus_restaurant": 1.7365, "tat_restaurant": 1.7759, "ukr_restaurant": 1.6804, "zho_finance": 0.6728, "zho_laptop": 1.126, "zho_restaurant": 1.0879} |
| ensemble_3seed | 0.9077 | 1.0448 | {"eng_laptop": 1.0312, "eng_restaurant": 0.9936, "jpn_finance": 0.9787, "jpn_hotel": 0.9798, "rus_restaurant": 1.3424, "tat_restaurant": 1.6342, "ukr_restaurant": 1.3481, "zho_finance": 0.5512, "zho_laptop": 0.8319, "zho_restaurant": 0.7572} |
| ensemble_calibrated | 0.9165 | 0.9446 | {"eng_laptop": 1.0023, "eng_restaurant": 0.7975, "jpn_finance": 0.9682, "jpn_hotel": 0.9672, "rus_restaurant": 1.0661, "tat_restaurant": 1.4865, "ukr_restaurant": 1.0627, "zho_finance": 0.5203, "zho_laptop": 0.8301, "zho_restaurant": 0.7453} |
