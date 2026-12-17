# PL-Marker: bản sao giữ fork của tác giả

Bản gốc: https://github.com/thunlp/PL-Marker, commit dd19a854abec018fd38b0b42312a0c233aef64e2.
Đây là bản thay thế độc lập cho bản `PL-Marker-kaggle` trước đó. Không dùng các file `plmarker_models.py` hoặc `plmarker_runtime.py` của bản trước.

## Những gì giữ nguyên

Giữ toàn bộ fork Transformers 2.5.1 của tác giả, các head NER/RE, attention mask, cách tạo ứng viên, loss, tokenizer BERT chậm, nhãn, giải mã và tiêu chí chọn checkpoint trên dev. Không viết lại BERT trên Transformers 5.

NER: 50 epoch, batch 8, eval batch 16, text 512, 256 cặp marker, mention tối đa 8 từ, save/eval mỗi 2000 bước, onedropout và lminit.

RE: 10 epoch, batch 8, eval batch 16, text 256, 16 cặp marker, save/eval mỗi 2500 bước, eval_logsoftmax, use_ner_results, không lminit. Train/dev dùng gold NER; test dùng dự đoán của NER cùng seed.

Cả hai: LR 2e-5, accumulation 1, AdamW gốc, epsilon 1e-8, weight decay 0, warmup 10%, clip 1, seed 42–46. Lệnh được lấy từ `scripts/run_train_ner_PLMarker.sh` và `scripts/run_train_re.sh`.

## Các thay đổi cần thiết

- `run_acener.py`, `run_re.py`: ưu tiên import fork đi kèm; thay Apex bằng torch AMP; cập nhật scheduler API; worker=0; bỏ giới hạn dữ liệu ẩn khi đường dẫn output chứa `test`; thêm đo thời gian và tùy chọn checkpointing.
- `transformers/src/transformers/optimization.py`: cập nhật cách truyền tham số cho phép toán tensor, giữ phương trình AdamW.
- `transformers/src/transformers/modeling_utils.py`: nạp checkpoint tensor với `weights_only=True`.
- `transformers/src/transformers/modeling_bert.py`: chỉ thêm tùy chọn activation checkpointing; không sửa head, attention hay loss.
- `scierc_data.py`: kiểm tra dữ liệu và chuyển cách ghi JSON thành JSONL trước khi giao cho loader gốc. Giữ nguyên nội dung, thứ tự, token và chỉ số span. Không loại bốn dòng quan hệ trùng trong train.
- Các script mới chỉ phục vụ chuẩn bị, kiểm tra, gọi lệnh và ghi báo cáo. `PATCH.diff` liệt kê đầy đủ khác biệt trong các file gốc.

AMP hiện đại thay Apex O1 nên phép tính hỗn hợp không được coi là bitwise tương đương môi trường năm 2022. Các kiểm tra CPU không xác nhận điểm F1 sau train.

## Chạy Kaggle

1. Upload ZIP mới thành Dataset; thêm Dataset đó vào Notebook. Không dùng ZIP cũ.
2. Bật Internet. Bật GPU cho train/infer. Kiểm tra `torch.cuda.is_available()` là True và Torch không có hậu tố `+cpu`.
3. Mở `KAGGLE_REPRODUCE.ipynb`. Cell đầu có đường dẫn Input của bạn; đổi nếu cần.
4. Chạy lần lượt các cell với `MODE="check"`. Chỉ tải config/vocab, kiểm tra CPU, không train.
5. Đổi `MODE="train-ner"`, chạy cell cuối. Mặc định chạy đủ seed 42–46. `SEEDS=[42]` cho phép chạy riêng một seed rồi tiếp tục seed khác ở phiên mới. Không đổi các siêu tham số khác nếu đang tái lập.
6. Lưu toàn bộ `/kaggle/working/plmarker_reproduce/ner_models` vào Notebook Output/Dataset.
7. Phiên riêng chạy RE: thêm Output NER vào Input; đặt `NER_ROOT` trỏ đúng thư mục `ner_models` chứa `seed_42`, v.v.; chọn `MODE="train-re"`, chạy các cell. Lưu toàn bộ `re_models`.
8. Phiên cuối: thêm cả NER/RE Output, đặt `NER_ROOT`, `RE_ROOT`; chọn `MODE="infer"`. Dùng đúng checkpoint được chọn trên dev của từng seed. Mặc định chạy lại dự đoán trên test SciERC.

Không cần cài `transformers` bằng pip hoặc chạy `pip install -e ./transformers`. Launcher sử dụng mã trong `transformers/src` trực tiếp, tránh pin tokenizers 0.5.2 trong setup.py cũ. Transformers 5 cài sẵn của Kaggle vẫn tồn tại nhưng không dùng trong tiến trình PL-Marker. Requirements không cài lại Torch, tokenizers, numpy hoặc huggingface-hub.

`CHECKPOINTING=True` trong notebook giúp giảm activation memory. Có kiểm tra loss/gradient CPU khớp khi bật/tắt; bộ nhớ GPU thực tế cần kiểm tra trên Kaggle. `FP32=False` sử dụng AMP fp16, không chuyển toàn bộ mô hình sang fp16 bằng `.half()`.

## Những gì cần giữ từ hai notebook train

Mỗi `seed_N` chứa checkpoint tốt nhất theo dev (mặc định tác giả giữ một checkpoint), tokenizer ở thư mục seed, `training_args.bin`, `arguments.json`, `run_manifest.json`, `results.json`, `timings.jsonl`, `process_time.json`. NER còn có `ent_pred_test.json`. RE cần file NER dự đoán cùng seed; inference cần checkpoint và tokenizer của cả hai giai đoạn, không chỉ các file dự đoán.

`summary.json` tổng hợp mean và cả hai định nghĩa std cho các seed đã chạy trong một lệnh. Nếu chạy từng seed ở phiên riêng, giữ từng thư mục seed và tổng hợp lại đủ năm seed trước khi so sánh paper.

Trong `timings.jsonl`, `train` là thời gian toàn hàm train, bao gồm đánh giá dev xen kẽ. `evaluate` là thời gian toàn hàm đánh giá, gồm chuẩn bị dữ liệu, forward và giải mã; `do_test=true` chỉ lượt test. Log gốc còn ghi thời gian vòng infer. `process_time.json` là thời gian toàn tiến trình. Không diễn giải các số này là thời gian forward thuần.

Bản này giữ khả năng lưu checkpoint của tác giả, chưa bổ sung resume optimizer/RNG giữa một seed. Nếu phiên bị ngắt, chạy lại seed đó trong output mới; không coi việc nạp riêng model weights là tiếp tục train chính xác.

## Phạm vi đã kiểm tra

Xem `CPU_CHECK.json`, `AUTHOR_PARITY.json`, `VALIDATION.json`. Đã dùng dữ liệu thật trong thư mục dự án, vocab SciBERT thật, encoder nhỏ hai tầng; không tải trọng số SciBERT đầy đủ và không train/GPU tại máy này. Kiểm tra bao gồm đủ train/dev/test, mẫu span/token/mask, nạp encoder-only checkpoint, khởi tạo head, forward/backward hữu hạn, save/load checkpoint và parity với mã gốc.

Môi trường CPU kiểm tra: Python 3.12, Torch 2.8 CPU, tokenizers 0.23.3. Python 3.13/Torch 2.11/CUDA của Kaggle chưa được chạy trực tiếp tại đây. Cần chạy cell `check` và quan sát batch đầu trên phiên GPU trước khi xác nhận tương thích môi trường đó. Điểm tái lập cần train đủ năm seed; không cam kết khớp tuyệt đối paper.

Bản sửa single-GPU: launcher chỉ cho tiến trình train thấy GPU đầu tiên qua CUDA_VISIBLE_DEVICES, để batch tổng vẫn là 8. Lỗi StopIteration xuất phát từ cách fork cũ đọc parameters() trong replica DataParallel; không phải do dataset. Đã qua CPU mini test; CUDA Torch 2.11 cần xác nhận trên Kaggle.
