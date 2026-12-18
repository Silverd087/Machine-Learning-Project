Flows: 3,255,465

Classifier: macro-F1 0.7514, macro PR-AUC 0.8233, binary F1 0.9436
Classifier, family level: macro-F1 0.8796; binary F1 0.9436
VAE: AUROC 0.7666, FPR at 95% detection 0.5595

| threshold / rule | precision | recall | F1 | benign FPR | benign | known_attack | unknown_attack | held-out detected | host alert precision | false alerts/h |
|---|---|---|---|---|---|---|---|---|---|---|
| fpr_0.01/proposal | 0.9032 | 0.9892 | 0.9442 | 0.0096 | 0.9089 | 0.0911 | 0.0000 | - | 0.4459 | 97.3 |
| fpr_0.01/override_benign | 0.8217 | 0.9893 | 0.8977 | 0.0195 | 0.8998 | 0.0911 | 0.0091 | - | 0.0876 | 847.2 |
| fpr_0.05/proposal | 0.9028 | 0.9892 | 0.9440 | 0.0097 | 0.9088 | 0.0911 | 0.0001 | - | 0.4386 | 100.3 |
| fpr_0.05/override_benign | 0.5959 | 0.9900 | 0.7440 | 0.0609 | 0.8618 | 0.0911 | 0.0471 | - | 0.0312 | 2687.2 |
