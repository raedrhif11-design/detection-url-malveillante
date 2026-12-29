# Evaluation honnete - detection d'URL de phishing

| Donnees | Accuracy | F1 | ROC-AUC | Faux positifs | Phishing manques | Top features |
|---|---|---|---|---|---|---|
| VRAIES donnees (URL complete) | 1.000 | 1.000 | 1.000 | 0.00% | 0.05% | url_length, path_length, question_count |
| VRAIES donnees (nom d'hote seul) | 0.833 | 0.819 | 0.899 | 9.15% | 24.35% | dot_count, url_length, has_ip |