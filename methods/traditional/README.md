# Traditional: MaxEnt span NER + Linear SVM RE

Mã nhóm tự cài, đã sao chép nguyên bản để giữ source hash. Không train/infer lại trong lần tổ chức finals.

Code: traditional_baseline.py; dependencies: requirements-traditional.txt; semantic checks: test_traditional_baseline.py. Kết quả5seed42–46 nằm ở ../../outputs/traditional_5seeds_outputs/seed_N; gồm ner.joblib, re.joblib, predictions, manifest, dev search và timer.

Nguồn ý tưởng: Kambhatla2004 https://aclanthology.org/P04-3022/ và Zhou2005 https://aclanthology.org/P05-1053/, được PURE https://aclanthology.org/2021.naacl-main.5/ dẫn về hướng RE truyền thống. Tổ hợp MaxEnt span NER+Linear SVM hiện tại là thiết kế nhóm, không phải exact reproduction một trong hai paper.

Các default CLI còn đường dẫn workspace cũ để bảo toàn source. Nếu cần reproduce sau này, truyền --data/--output tường minh theo finals; kế hoạch hiện tại chỉ đọc outputs. Các manifest giữ đường dẫn lịch sử là provenance, không phải yêu cầu đường dẫn đó tồn tại trên máy khác.

Tài liệu nhóm và kết quả cũ chuyển sang ../../docs/TRADITIONAL_LEGACY_README.md và TRADITIONAL_PREVIOUS_RESULTS.md. Không mặc định áp dụng thời gian GPU RTX cho baseline đã chạy CPU2threads.
