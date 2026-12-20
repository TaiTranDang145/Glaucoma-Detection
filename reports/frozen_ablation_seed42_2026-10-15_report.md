# Ablation seed 42 và external evaluation REFUGE — 2026-10-15

**Kết quả chính:** chưa xác lập được lợi ích của việc ghép CDR tự động vào Global. Trên PAPILA test, hai cấu hình cùng AUC 0,8658; trên REFUGE, fusion đạt 0,6830 so với Global 0,6878. Các khoảng tin cậy của chênh lệch đều chứa 0. Đây là kết quả một seed, không phải bằng chứng tương đương giữa hai phương pháp hay bằng chứng ổn định toàn pipeline.

## Thiết kế đã chạy

- Dùng lại đúng backbone, segmenter và fusion đã chốt trong bundle `clinical_oof_v2_seed42_20261015_run02/seed_42/bundle.pt`. Không huấn luyện lại image models và không chọn lại fusion theo kết quả ablation.
- Giữ nguyên 236 ảnh train / 58 calibration / 62 validation / 64 test, chia theo bệnh nhân. Calibration không tham gia huấn luyện hay chọn checkpoint của bất kỳ thành phần nào.
- Train dùng CDR OOF; các role còn lại dùng segmenter cuối. Global dùng cùng cache 1024 chiều đã kiểm tra hash checkpoint và căn chỉnh ID.
- Ba head mới: Global, CDR đơn lẻ, Global + CDR hằng số. Mỗi head dùng seed 42, 40 epoch, weighted BCE, AdamW lr 0,001, weight decay 0,01, cosine schedule và batch 16; chọn bằng source validation AUC, hòa điểm dùng BCE. Fusion cũ cũng có cùng ngân sách 40 epoch.
- Global và fusion dùng LayerNorm → Dropout(0,2) → Linear; CDR đơn lẻ dùng Dropout → Linear(1,1), có 2 tham số. Không dùng LayerNorm(1) vì nó xóa thông tin của một scalar.
- Đối chứng hằng số ghép thêm giá trị 0 sau chuẩn hóa, có cùng 3076 tham số và khởi tạo seed với fusion. Global đơn thuần có 3073 tham số. Chọn epoch theo cùng quy tắc có thể cho epoch khác nhau.
- Mỗi cấu hình fit Platt calibration trên role calibration và chọn ngưỡng Youden trên raw probability của validation. Giữ nguyên ngưỡng khi chạy REFUGE; không ép các mô hình có cùng specificity hay sensitivity.
- Khóa và lưu hash các head, scaler, calibrator, ngưỡng **trước khi** chạy REFUGE. Global resize 224, segmenter resize 256, cùng center-square-pad và ImageNet normalization của bundle.
- REFUGE gồm 1200 ảnh / 120 ảnh dương tính; cả ba partition gốc đều là external đối với PAPILA. Nhãn và mask REFUGE chỉ dùng tính chỉ số. Mask gốc được mở sau khi đã lưu toàn bộ dự đoán; không fitting hoặc chọn mô hình trên REFUGE.

## PAPILA test — 64 ảnh, 13 dương tính

| Cấu hình | AUC | KTC 95% AUC | Sensitivity | Specificity | TP / FN / TN / FP | Brier sau calibration |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| Global + head mới | 0.8658 | [0.7468; 0.9646] | 69.23% | 86.27% | 9 / 4 / 44 / 7 | 0.1116 |
| CDR tự động đơn lẻ | 0.8816 | [0.7111; 0.9875] | 61.54% | 98.04% | 8 / 5 / 50 / 1 | 0.1133 |
| Global + CDR tự động | 0.8658 | [0.7535; 0.9569] | 46.15% | 90.20% | 6 / 7 / 46 / 5 | 0.1112 |
| Global + CDR hằng số | 0.8627 | [0.7530; 0.9548] | 69.23% | 84.31% | 9 / 4 / 43 / 8 | 0.1135 |

Độ nhạy tại đây là điểm vận hành do validation nguồn quyết định, không phải so sánh ở cùng specificity. Fusion phát hiện 6/13 ca, Global phát hiện 9/13 ca; không điều chỉnh lại ngưỡng theo test. CDR đơn lẻ có AUC cao nhất về điểm ước lượng, nhưng dữ liệu nhỏ và KTC rộng, chưa đủ kết luận nó tốt hơn Global.

## REFUGE — toàn bộ 1200 ảnh

| Cấu hình | AUC | KTC 95% AUC | Sensitivity | Specificity | TP / FN / TN / FP | Brier sau calibration |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| Global + head mới | 0.6878 | [0.6350; 0.7391] | 65.83% | 65.28% | 79 / 41 / 705 / 375 | 0.1083 |
| CDR tự động đơn lẻ | 0.6377 | [0.5824; 0.6960] | 71.67% | 36.94% | 86 / 34 / 399 / 681 | 0.3127 |
| Global + CDR tự động | 0.6830 | [0.6270; 0.7369] | 50.83% | 77.87% | 61 / 59 / 841 / 239 | 0.1147 |
| Global + CDR hằng số | 0.6758 | [0.6216; 0.7281] | 75.00% | 50.65% | 90 / 30 / 547 / 533 | 0.1143 |

Ở ngưỡng nguồn, fusion phát hiện 61/120 ca, Global phát hiện 79/120; fusion có specificity cao hơn. CDR đơn lẻ có 681 false positive và Brier tăng lên 0,3127, cho thấy calibration/điểm vận hành nguồn chuyển miền kém.

## Chênh lệch AUC có ghép cặp

![AUC và khoảng tin cậy bootstrap](figures/frozen_ablation_seed42_auc.png)

Bootstrap percentile 2000 lượt, seed 42; PAPILA lấy mẫu theo bệnh nhân, REFUGE theo ảnh vì thiếu patient grouping. Loại và đếm các lượt chỉ có một lớp. Có 1999 lượt hợp lệ trên PAPILA test và 2000 trên REFUGE all. KTC chỉ phản ánh sampling uncertainty ở mô hình đã cố định, không phản ánh randomness huấn luyện.

| Đối chiếu | PAPILA test: ΔAUC [KTC 95%] | REFUGE all: ΔAUC [KTC 95%] |
| --- | --- | --- |
| Global + CDR tự động − Global | +0.0000 [-0.0259; +0.0240] | -0.0047 [-0.0190; +0.0103] |
| CDR tự động đơn lẻ − Global | +0.0158 [-0.1823; +0.1649] | -0.0501 [-0.1226; +0.0241] |
| Fusion − Global + hằng số | +0.0030 [-0.0068; +0.0129] | +0.0073 [-0.0062; +0.0219] |

Đối chứng cùng kích thước head cũng chưa cho bằng chứng rõ ràng rằng thông tin CDR cải thiện AUC. Khoảng tin cậy chứa 0 không chứng minh hai mô hình tương đương.

## REFUGE theo partition gốc

AUC pooled có các cặp ảnh khác partition; vì vậy cần đọc cùng kết quả từng partition. Mỗi partition có 400 ảnh, 40 dương tính.

| Partition | Global | CDR đơn lẻ | Fusion | Global + hằng số | ΔAUC Fusion − Global [KTC 95%] |
| --- | ---: | ---: | ---: | ---: | --- |
| REFUGE-Validation400 | 0.7165 | 0.7000 | 0.7026 | 0.7019 | -0.0139 [-0.0344; +0.0049] |
| Test400 | 0.6903 | 0.6786 | 0.6731 | 0.6763 | -0.0172 [-0.0396; +0.0018] |
| Training400 | 0.6845 | 0.6112 | 0.6679 | 0.6695 | -0.0166 [-0.0357; +0.0026] |

Fusion có điểm ước lượng AUC thấp hơn Global trong cả ba partition; các KTC chênh lệch vẫn chứa 0. Các kết quả này không ủng hộ claim cải thiện domain generalization của fusion hiện tại.

## Chất lượng CDR

| Tập | N | MAE | Pearson r | Cup dự đoán rỗng |
| --- | ---: | ---: | ---: | ---: |
| PAPILA test | 64 | 0.0649 | 0.8853 | 0 |
| REFUGE all | 1200 | 0.2743 | 0.0962 | 159 |
| REFUGE Validation400 | 400 | 0.2565 | 0.1695 | 11 |
| REFUGE Test400 | 400 | 0.2630 | 0.2516 | 9 |
| REFUGE Training400 | 400 | 0.3034 | 0.1679 | 139 |

Không có disc dự đoán rỗng trên REFUGE. Training400 có 139/400 cup rỗng; Validation400 và Test400 lại có CDR dự đoán trung bình cao hơn CDR gốc. Đây là dấu hiệu lỗi phụ thuộc partition/acquisition. PAPILA dùng consensus mask của dự án, REFUGE dùng vertical CDR từ mask native với encoding cup=0, disc=128, background=255; quy trình reference khác nhau nên không diễn giải mọi chênh lệch MAE như một hiệu ứng duy nhất. Không thể gọi CDR hiện tại là đặc trưng giải phẫu bất biến.

## Hệ quả đối với contribution

1. Chưa nên lấy tăng AUC trong miền hoặc tăng tổng quát hóa của naive fusion làm contribution. Kết quả một seed hiện tại không xác lập được các lợi ích đó.
2. Bước nghiên cứu tiếp theo có giá trị là **oracle ablation**: train Global + CDR từ annotation nguồn, giữ đúng roles và calibration; dùng CDR annotation đích chỉ cho một nhánh diagnostic upper bound được ghi rõ, tách khỏi đánh giá autonomous. Nhánh này kiểm tra trực tiếp CDR đo chính xác có giá trị bổ sung hay không.
3. Nếu oracle giúp còn predicted CDR không giúp, tiếp tục audit segmentation theo partition và xây dựng reliability-aware fusion. Confidence/quality gating phải được học/chọn trên nguồn hoặc tập phát triển riêng, giữ một external dataset khác chưa dùng để xác nhận cuối cùng.
4. Sau khi cố định phương pháp, lặp toàn backbone/segmenter/head qua nhiều seed để đo training variability. Không dùng bootstrap của một seed thay thế bước này. REFUGE hiện đã được xem để chẩn đoán; phương pháp được phát triển dựa trên kết quả này không nên tiếp tục gọi REFUGE là tập confirmatory chưa chạm tới.

## Kiểm chứng và truy vết

- 41/41 unit tests pass, gồm synthetic training/export/external evaluation, scalar CDR giữ được tín hiệu, prediction replay và invariance với nhãn test.
- Fusion replay trên toàn 420 feature rows của PAPILA đạt tolerance 1e-6 cho raw probability và giữ nguyên binary predictions.
- Kiểm chứng độc lập bằng API bundle gốc trên 48 ảnh REFUGE, 16 ảnh mỗi partition và giữ batch size/boundaries gốc: max chênh lệch raw probability < 9e-8; CDR giống nhau và toàn bộ binary predictions trùng.
- Lần kiểm tra sơ bộ với batch 24 thay vì 16 có chênh logit tối đa 0,00036231 vượt tolerance đặt chặt; lần kiểm tra đúng batch xác nhận sai số số học theo batch. Không thay đổi mô hình hoặc dự đoán để xử lý kiểm tra này.
- Runtime thí nghiệm: 155.98 giây, gồm train ba head và đánh giá REFUGE; không bao gồm huấn luyện bundle trước đó, unit tests và replay bổ sung.
- Bundle nguồn SHA-256: `abff4d7ab2dbc8309a1220745004586a6e693fb7e7cb97fe83355e0f125f2f51`.

| Mode | Epoch chọn trên nguồn | Ngưỡng raw probability |
| --- | ---: | ---: |
| global | 5 | 0.3834659457 |
| cdr | 40 | 0.7025409341 |
| global_constant | 8 | 0.3381338120 |
| global_cdr | 9 | 0.5735082626 |

- [Hướng dẫn tái lập](../docs/frozen_ablation.md)
- [Aggregate summary](../results/frozen_ablation_seed42_20261015/summary.json), [CSV chỉ số](../results/frozen_ablation_seed42_20261015/aggregate_metrics.csv)
- [Protocol](../results/frozen_ablation_seed42_20261015/protocol.json), [frozen model hashes](../results/frozen_ablation_seed42_20261015/source_models_frozen_before_refuge.json), [bundle replay](../results/frozen_ablation_seed42_20261015/refuge_official_bundle_replay.json)
- Raw per-image outputs, features và checkpoint chỉ lưu local trong `outputs/frozen_ablation_seed42_20261015/`; không đưa vào báo cáo aggregate.
