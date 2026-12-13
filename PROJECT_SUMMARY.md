# Tóm tắt dự án: ADNI – MIND dự đoán FC (giai đoạn preprocess)

Cập nhật: 2026-11-25. File này dùng để bắt đầu phiên Claude mới trên máy trạm mà không phải giải thích lại.
Khi mở phiên mới, nói: "Đọc PROJECT_SUMMARY.md rồi tiếp tục từ mục Việc tiếp theo."

Thư mục code: repo này (git). Mọi đường dẫn, image và giới hạn tài nguyên nằm ở `config/paths.sh`.
Dữ liệu: `$WORK=/home/thupnm/thupnm-wp/adni_work` gồm `raw/` (tarball giải nén theo nhóm), `bids/` (BIDS gộp các nhóm), `tables/` (bảng query/ADNI), `freesurfer/`, `derivatives/`, `work/`, `logs/`, `license.txt`.
Thư mục cũ `thupnm-wp/bids` và `thupnm-wp/fmriprep` (ds002748) thuộc project khác, không dùng.

## 1. Mục tiêu nghiên cứu

- Cohort ADNI, 3 nhóm CN / MCI / AD. Mỗi subject đúng **1 T1 + 1 rs-fMRI**, đạt QC.
- **Aim 1:** Normative model chỉ fit trên CN (Ridge/MLP, cross-fitting 5 fold) dự đoán FC từ MIND, khoảng cách giữa vùng, cặp mạng, FD, scanner/phase, tuổi, giới. Tính residual chuẩn hóa = (FC quan sát − FC kỳ vọng) / SD kỳ vọng.
- **Aim 2 (chốt hướng 1, 2026-12-12):** Graph Transformer trên graph **200 node** với **attention có gate theo độ lệch normative** (deviation-gated attention): mỗi cạnh có FC, MIND, residual chuẩn hóa từ normative (FC kỳ vọng + độ bất định, chỉ học trên CN); độ lệch |z| quyết định mức chú ý (nhân/gate), không chỉ cộng bias. Nhánh normative đặt trong mạng nhưng **chỉ học từ CN, không nhận gradient của loss phân loại** (stop-gradient; tránh "chuẩn" bị nhãn kéo lệch và rò rỉ). Phân loại CN/MCI, MCI/AD, CN/AD và 3 lớp. Baseline: LR, SVM, XGBoost, GCN, GAT, BrainNetCNN, và **Aim 2 cũ** (Graph Transformer edge-biased, residual là 1 kênh cạnh cộng vào attention). Ablation: FC → +MIND → +residual dạng bias (Aim 2 cũ) → +residual dạng gate → nhánh normative trong mạng vs normative Aim 1 cố định. Luận điểm chính: diễn giải (cạnh lệch chuẩn nào được dùng để chẩn đoán) + điều kiện cấu trúc→chức năng; độ chính xác chỉ cần ≥ baseline 2 bước (NormMoX: train cùng lúc không tự tốt hơn).
- **Hướng phụ (bài riêng nếu tốt, làm sau Aim 2):** cross-attention MIND↔FC (2 luồng, không dùng residual/normative); vừa là đối chứng "không có normative" cho Aim 2, vừa thử như một bài báo riêng. Tính mới yếu hơn (cross-attention cấu trúc–chức năng cho AD đã có với DTI: CT-GAN, HGTrans, DCMAT, BrainSymphony); điểm mới = MIND thay DTI (không cần DTI, chỉ cần T1).
- **Aim 3:** Diễn giải vùng, mạng và đặc trưng quan trọng; dựa trên bản đồ gate (kiểm tra cạnh có gate cao trùng cạnh lệch nhiều ở AD).
- Đánh giá: nested CV chia theo subject, phân tầng; ComBat chỉ fit trên training fold. Validation ngoài trên **OASIS**.
- Feature: MIND (từ FreeSurfer), FC, ALFF.

## 2. Dữ liệu

- Ảnh tải từ ADNI theo danh sách Image ID lấy từ query DB của người dùng. Chẩn đoán lấy ở mốc **baseline (bl)**.
- Đã chuyển sang BIDS, nén, để tại `/shared-data/adni_sfmri` (bản gốc, **chỉ đọc**, không ghi vào đây).
- Giải nén vào thư mục account riêng trên máy trạm: `$WORK/bids`. **Mọi nhóm gộp chung một thư mục BIDS**; nhãn chẩn đoán để ở bảng riêng, pipeline không biết nhóm.
- Hiện có 3 tarball `ad_bids.tar.gz` (17 GB), `mci_bids.tar.gz` (61 GB), `cn_bids.tar.gz` (24 GB), **chưa phải bản final**. AD và MCI chắc chắn dùng được; CN chờ bản final. Làm **AD trước**, rồi MCI, CN thêm sau.
- Chuyển BIDS bằng **dcm2bids**. ID là `sub-<RID>`, **không có thư mục `ses-`**: nhiều ảnh phân biệt bằng `run-XX`, nên lần khám phải suy từ ngày chụp (JSON hoặc `sourcedata/`). Có `sourcedata/<PTID>`. Khi gộp nhóm phải kiểm tra trùng RID.
- Bảng query: khoinguyen lấy từ DB lab qua DBeaver. Người dùng sẽ gửi câu SQL và CSV kết quả vào `$WORK/tables/`. Nếu DB có `DXSUM`/`ADNIMERGE`/`MAYOADIRL_MRI_FMRI_NFQ` thì lấy từ DB, không thì tải trên IDA.
- Một subject có thể có **nhiều T1 hoặc nhiều BOLD**, nên cần script chọn ảnh.
- Kết quả kiểm tra AD (2026-11-25):
  - Query `tables/ad_fmri_image_ids.csv`: `visit JOIN mri JOIN fmri`, `visit_month=0`, raw_t1 + raw_fMRI. Có 179 dòng (tích chéo T1×fMRI trong cùng visit), 135 subject, 172 T1, 140 fMRI. `subject_id` là **hash**, không có RID/PTID/tuổi/giới. Ngày chụp ảnh (`record_date.1`) khác ngày visit (`record_date`).
  - BIDS `raw/ad_bids`: 122 subject (RID 4024–10879). 6 subject không có BOLD, 1 subject không có T1. JSON đã ẩn danh: **không có Image ID, ngày chụp hay RID**. `sourcedata/` rỗng, không có log dcm2bids, `participants.tsv` chỉ là file mẫu.
  - **Chưa nối được run trong BIDS với `image_id`.** Cần từ khoinguyen: bảng subject (hash → RID/PTID, tuổi, giới) và file mapping/log chuyển đổi (Image ID → `sub-X_run-Y`).
  - 48/125 BOLD là **multiband** (ADNI3/4, TR 0.607 s). Nếu loại hết multiband thì mất khoảng 40% dữ liệu → cần xem lại quy tắc "tách/loại multiband" ở mục 4.
- Người dùng có đủ dung lượng ổ đĩa.

## 3. Quyết định đã chốt

| Mục | Quyết định |
|---|---|
| Cấu trúc code | `01_preprocess/` (các bước riêng) và `02_features/` (MIND, FC, ALFF, distance). ComBat và model ở giai đoạn sau |
| Công cụ | MRIQC (chỉ QC) → fMRIPrep (preprocess) → XCP-D (denoise, FC, ALFF) |
| Version (giữ nguyên đến hết, kể cả OASIS) | `nipreps/mriqc:24.0.2`, `nipreps/fmriprep:25.2.7`, `pennlinc/xcp_d:26.3.0` |
| FreeSurfer | **Chạy lại từ đầu** bên trong fMRIPrep cho mọi subject, không dùng output cũ của lab (cohort khác) |
| Không gian output | CIFTI fsLR-91k: `--output-spaces MNI152NLin6Asym:res-2 --cifti-output 91k` |
| Atlas | XCP-D `4S256Parcels`, chỉ lấy **index 1–200** = Schaefer2018 v0.14.3, 200 parcels, 7 networks (100 LH + 100 RH, tên `LH_Vis_1`…`RH_Default_pCunPCC_3`), **đã xác nhận 2026-11-25** từ file nhãn trong image (bản copy: `$WORK/atlases/4S256Parcels/`). Index 201–256 là dưới vỏ/tiểu não (CIT168, HCP thalamus/subcortical, MDTB cerebellum), không dùng. MIND dùng `Schaefer2018_200Parcels_7Networks_order` (cùng thứ tự), map về từng subject |
| Denoise | Chính: `36P` (có GSR). Độ nhạy: `acompcor` (không GSR) |
| Motion | `--fd-thresh 0.5`; độ nhạy ở 0.3. FC phải lấy từ dữ liệu đã censor, không dùng dữ liệu interpolated |
| Lọc tần số | 0.01–0.08 Hz (cần cho ALFF), `--smoothing 0`, `--despike y` |
| SDC | `--use-syn-sdc warn`; ghi lại phương pháp SDC thực tế cho từng subject |
| Slice timing | **BẬT STC** (chốt 2026-11-28, giống pipeline ADNI rs-fMRI 2025–26). SliceTiming thiếu bổ sung từ bảng NFQ của ADNI (`03c_slicetiming.py`) → 499/509 subject có STC; 10 Philips ADNI4 multiband (2 AD, 8 MCI) không có STC (bảng ghi như đơn lát, sai với MB3), ghi `stc_applied` làm covariate/sensitivity |
| Chạy tăng dần | Được, vì mỗi subject chạy riêng. Ngưỡng QC dùng toàn bộ dữ liệu (MRIQC outlier, Euler theo site) và QC cuối tính lại khi có đủ 3 nhóm. Chốt denoise khi đã có CN |
| Chạy dài | Server **không có Slurm/Apptainer**, chỉ có Docker (chạy `-u $(id -u):$(id -g)`). Mọi việc dài chạy trong tmux phiên `adni`, mỗi việc một cửa sổ. Script phải chạy lại được sau sự cố: bỏ qua subject xong, dọn `IsRunning` của FreeSurfer |
| Tài nguyên | Máy 32 core, 125 GB RAM, dùng chung với người khác → giới hạn `MAX_CPUS=26`, `MAX_MEM_GB=100` (2 user khác dùng < 1 core, 10–17 GB; chừa 6 core / 25 GB) |
| Kiến trúc (chốt 2026-12-12) | Đóng góp chính = **hướng 1**: Graph Transformer với attention gate theo độ lệch normative (nhánh normative chỉ học trên CN, stop-gradient). Aim 1 giữ nguyên (normative Ridge/MLP, kết quả khoa học + baseline). Aim 2 cũ (edge-biased) thành baseline/ablation. Hướng 2 (cross-attention MIND↔FC) làm thử sau, đối chứng + bài riêng nếu kết quả tốt |
| Lưu trữ (chốt 2026-12-02) | Quota 500 GB/user (ổ 3.6 TB dùng chung). **Không giữ BOLD thể tích MNI** (`*_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz`, ~1.2 GB/subject = 70% output fMRIPrep): `05_xcpd.sh` tự xóa sau khi XCP-D xong (`XCPD_KEEP_VOLUME=1` để giữ). Giữ JSON, boldref, mask, xfm.h5, FreeSurfer → cần phân tích thể tích thì chạy lại phần BOLD của fMRIPrep (~1 giờ/subject, dùng lại anat). XCP-D CIFTI chỉ cần file đó tồn tại (chọn không gian cho báo cáo); chạy lại XCP-D thì script dựng bản sao hard link đặt boldref vào tên đó (kiểm trên sub-10663: 28/28 file y hệt). Ước tính ~1.15 GB/subject → 509 ≈ 580 GB, ~1000 subject ≈ 1.15 TB |

## 4. Quy tắc chọn 1 T1 + 1 BOLD (cố định trước, không xét nhãn bệnh)

1. Lập bảng kê mọi T1/BOLD: subject, session, run, `SeriesDescription`, TR, số volume, Image ID, ngày chụp (nối với bảng query).
2. Lọc thô: bỏ BOLD dưới **4.5 phút** (chốt 2026-11-25), bỏ T1 đã qua xử lý. **Giữ multiband** (ADNI3/4: 482 vol × 0.607 s = 4.88 phút); khác biệt protocol xử lý bằng biến scanner/protocol trong model và ComBat.
3. Chạy MRIQC trên các ảnh ứng viên.
4. Chỉ giữ cặp T1 + BOLD cùng lần khám, đạt MRIQC; chọn lần khám gần mốc chẩn đoán baseline nhất.
5. BOLD: run dài nhất, rồi đến `fd_mean` thấp nhất. T1: theo **danh sách ưu tiên sequence chốt sẵn sau audit MCI**, rồi đến CNR cao nhất.
6. Không còn cặp hợp lệ thì loại subject và ghi lý do. Subject đã chọn thì không chọn lại khi thêm dữ liệu.
7. Xuất `manifest.tsv` và một file `--bids-filter-file` cho mỗi subject.

## 5. Pipeline preprocess

| Bước | Việc | Output |
|---|---|---|
| 0 | Giải nén sang `$WORK/bids` | BIDS làm việc |
| 1 | Audit: BIDS validator, CuBIDS, thống kê acquisition và metadata | Bảng kê, nhóm acquisition |
| 2 | MRIQC trên ảnh ứng viên, lọc outlier không dùng nhãn | Danh sách đạt QC |
| 3 | Chọn ảnh theo mục 4 | `manifest.tsv`, filter |
| 4 | Pilot 10–20 subject, phủ các hãng máy | Chốt flag, thời gian, dung lượng |
| 5 | fMRIPrep toàn bộ (`--fs-subjects-dir $WORK/freesurfer`) | BOLD fsLR-91k, confounds, FreeSurfer |
| 6 | XCP-D `--mode none` khai báo đủ tham số | FC, ALFF, QC |
| 7 | QC cuối | `qc_final.tsv` |

QC cuối dự kiến theo pipeline ADNI (arXiv 2602.03278): loại khi censor trên 30% số frame, còn dưới **4 phút** dữ liệu sau censor (chốt 2026-11-25, thay cho 5 phút vì multiband), hoặc Euler number là outlier trong từng site. Thêm: kiểm tra coverage của 200 node (vùng trán ổ mắt và thái dương dễ bị NaN).
`qc_final.tsv` cần các cột: mean FD, số frame còn lại, hãng máy, phase, tuổi, giới, nhóm, phương pháp SDC.

Lưu ý cho giai đoạn feature: code MIND (github.com/isebenius/MIND) mới được test với FreeSurfer 5.3; với Schaefer có thể phải sửa danh sách vùng bị loại (medial wall).

## 6. Trạng thái và việc tiếp theo

Đã làm (2026-11-25):
- Tạo `$WORK`, `config/paths.sh`, `.gitignore`, `git init`. Copy `license.txt`.
- `01_preprocess/00_extract.sh <ad|mci|cn>`: giải nén vào `$WORK/raw/<nhóm>_bids`, bỏ `tmp_dcm2bids/`, đánh dấu xong bằng `.extract_done`, log ở `$WORK/logs/extract_<nhóm>.log`.
- Đang chạy trong tmux `adni`: cửa sổ `extract-ad` (giải nén AD) và `pull` (pull 3 image đúng version; trên máy đang có bản cũ fmriprep 25.2.5 và xcp_d 26.2.0, không dùng).

- AD đã giải nén (122 subject), pull đủ 3 image, gộp vào `$WORK/bids` (`01_preprocess/01_merge_bids.sh`, hard link, bỏ 7 JSON mồ côi, nhãn ở `tables/group_labels.tsv`).
- Audit AD (`01_preprocess/02_audit.py` → `$WORK/audit/inventory.tsv`, `subject_summary.tsv`, `report.txt`):
  - 57 subject đúng 1 T1 + 1 BOLD; 25 cần chọn ảnh; 6 không có BOLD; 1 không có T1; **33 chỉ có BOLD dưới 5 phút**.
  - BOLD dưới 5 phút phần lớn là protocol multiband chuẩn ADNI3/4 (482 vol × 0.607 s = 4.88 phút). **Quy tắc "bỏ BOLD < 5 phút" và "loại multiband" phải xem lại**, nếu không sẽ mất khoảng 1/3 AD.
  - **Không có fieldmap** → SDC chỉ có fieldmap-less SyN.
  - **Philips (24 BOLD): thiếu SliceTiming, TotalReadoutTime và PhaseEncodingDirection** → không có slice timing, SyN-SDC sẽ bị bỏ qua nếu không bổ sung PED.
  - T1: 12 loại SeriesDescription (MPRAGE, Accelerated MPRAGE, IR-FSPGR...).
- `status.sh`: xem nhanh tiến độ mà không cần vào tmux.

- Chốt 2026-11-25: BOLD ≥ 4.5 phút, giữ multiband, QC cuối ≥ 4 phút sau censor. Số trong `sub-XXXX` là RID (đã xác nhận).
- MRIQC AD đang chạy (`01_preprocess/03_mriqc.sh`, 2 core / 8 GB mỗi subject, khoảng 11 phút/subject). Giới hạn chung tăng lên 26 core / 100 GB (2 user khác dùng < 1 core).
- `01_preprocess/04_fmriprep.sh`: chạy fMRIPrep theo từng subject, chạy lại được, dọn `IsRunning`, nhận `$WORK/filters/<sub>.json` nếu có, TemplateFlow chung ở `$WORK/templateflow`. Mặc định 8 core / 32 GB.
- **Chạy thử fMRIPrep sub-6179** (Siemens Skyra, TR 3 s, 197 vol) bắt đầu 2026-11-25 14:45 trong tmux cửa sổ `fmriprep-test`: workflow dựng OK, SyN-SDC (EstimatorType.ANAT) và slice timing bật, FreeSurfer đang chạy. Mục đích: bắt lỗi kỹ thuật, đo thời gian và RAM, chưa phải pilot.
- MCI: khoinguyen đã xác nhận bản hiện tại là final → đang giải nén, gộp, audit.
- CN: khoinguyen đang chuẩn bị bản final. **Xử lý trên chính máy này, cùng hàng đợi, cùng script** (không chia máy, vì CN là nhóm tham chiếu của normative model).

- MCI đã gộp (395 subject, không trùng RID). Tổng 517 subject: 347 đúng 1 cặp, 163 cần chọn ảnh, 7 thiếu ảnh. AD và MCI rất cân bằng về hãng máy (Siemens 66/64%, Philips 20/22%, GE 14/14%), multiband (39/39%) và TR. MRIQC MCI tự chạy sau AD (tmux `mriqc-mci`, `MRIQC_JOBS=9`).
- Review pipeline 2026-11-25, **cần chốt trước pilot** (đề xuất trong ngoặc):
  1. Slice timing: Philips (22% BOLD) không có SliceTiming → (`--ignore slicetiming` cho tất cả, để đồng nhất).
  2. SDC: Philips không có PhaseEncodingDirection → SyN-SDC bị bỏ qua ở Philips → (pilot so sánh trên vài subject: SyN cho tất cả sau khi bổ sung PED cho Philips, hoặc không SDC cho tất cả).
  3. Motion: multiband TR 0.6–0.8 s có nhiễu hô hấp trong tham số motion làm FD tăng giả → (XCP-D `--motion-filter-type notch` cho run TR < 1 s; kiểm tra phân bố FD theo protocol trong pilot).
  4. Độ dài scan khác nhau (4.9–10 phút) → (lưu parcel timeseries đã censor, tự tính FC trong `02_features`; làm thêm phân tích độ nhạy cắt về cùng thời lượng).
  5. XCP-D `--mode none`: khai báo đủ `--file-format cifti --input-type fmriprep --atlases 4S256Parcels --nuisance-regressors 36P --despike y --lower-bpf 0.01 --upper-bpf 0.08 --bpf-order 2 --fd-thresh 0.5 --min-time 240 --output-type censored --dummy-scans auto --smoothing 0 --min-coverage 0.5 --linc-qc y --abcc-qc n`. Kiểm tra ALFF được tính trên dữ liệu nào.
  6. MRIQC outlier theo lớp protocol (hãng máy × multiband), không chỉ theo hãng; xem trực quan báo cáo của ảnh bị đánh dấu và một mẫu ngẫu nhiên. FreeSurfer: Euler + xem trực quan, chú ý AD (teo não).
  7. Harmonization: nhiều site nhỏ → ComBat theo scanner/protocol thay vì từng site. Vẫn cần tuổi, giới (ADNIMERGE theo RID).

- Cập nhật 2026-11-25 21:50:
  - **fMRIPrep chạy thử sub-6179 xong trong 2 giờ 42 phút** (8 core, gồm cả FreeSurfer). Output 1.1 GB + FreeSurfer 296 MB. Còn phải xem RAM đỉnh và báo cáo HTML để chọn tài nguyên cho pilot.
  - **MRIQC lỗi hết RAM ở 8 GB**: 24 subject AD bị OOM ở synthstrip; sub-5018 bị OOM rồi **treo 6 tiếng** làm hàng đợi AD không kết thúc; sub-6820 bị `BrokenProcessPool` (có lẽ cũng OOM). Đã sửa: 16 GB/subject (`MRIQC_MEM_GB`) và timeout 3 giờ/job (`MRIQC_TIMEOUT`), quá giờ thì dừng container và đánh dấu lỗi. Hàng đợi MCI + chạy lại AD lỗi đang chạy 12 job.
  - **sub-6264 (AD): file BOLD hỏng ngay trong tarball gốc** (gzip bị cắt cụt, 32112640 byte). Cần khoinguyen chuyển đổi lại. Đang kiểm tra gzip mọi file → `$WORK/audit/gzip_check.tsv`.
  - Số trong `sub-XXXX` là RID: 395/405 thư mục PTID trong `mci_bids/sourcedata` khớp `sub-<phần số cuối PTID>`.

- **2026-11-26: MRIQC xong** (516/517; chỉ sub-6264 lỗi do BOLD hỏng). Kiểm tra gzip 1214 ảnh: chỉ file đó hỏng. Group report ở `derivatives/mriqc/group_{T1w,bold}.{tsv,html}`.
- **Chọn ảnh xong** (`01_preprocess/03b_select.py` → `$WORK/selection/`, `$WORK/filters/<sub>.json` cho mọi subject được chọn):
  - Chọn được **509/517** (AD 114, MCI 395). Loại 8 AD: 6 không có BOLD, 1 không có T1, sub-6264 (file hỏng).
  - Outlier Tukey theo lớp protocol (BOLD: hãng × MB; T1: hãng × MPRAGE/IR-FSPGR), chỉ phía xấu; nhẹ 1.5·IQR, nặng 3·IQR. T1: cjv, cnr, efc, qi_1, snr_total (bỏ fber vì = -1 ở 312/686 T1). BOLD: fd_mean, tsnr, dvars_std, aor, aqi, efc.
  - T1 ưu tiên: chuẩn (Accelerated MPRAGE / Philips MPRAGE / IR-FSPGR) > Philips SENSE2 > HS/CS (ADNI4) > _ND/ORIG; outlier nặng xuống cuối; rồi CNR. BOLD: outlier nặng xuống cuối, rồi dài nhất, rồi fd_mean.
  - **88 subject được chọn có ảnh outlier (27 nặng)** → `selection/qc_review.tsv`, cần xem báo cáo MRIQC bằng mắt trước khi quyết định loại. Outlier chủ yếu: BOLD aor/aqi/fd_mean, T1 cjv.
  - fd_mean trung vị AD > MCI ở mọi lớp (vd Siemens MB 0.214 vs 0.161) → motion là biến gây nhiễu cần kiểm soát.

- **Chính sách QC ĐÃ CHỐT 2026-11-26 (giữ mẫu tối đa, chỉ loại dữ liệu thật sự không dùng được)**. Tham khảo chính: Rutherford et al. 2026, "A Pipeline for ADNI Resting-State Functional MRI Processing and Quality Control" (arXiv 2602.03278; ADNI GO/2/3, fMRIPrep + MRIQC): giữ 2026/2611 session (78%). Họ loại: outlier MRIQC ở ±4 SD sau biến đổi SHASH (9% session), FreeSurfer/fMRIPrep lỗi, Euler outlier theo site, > 30% frame bị censor (FD > 0.5 mm) hoặc < 5 phút sạch. Philips thiếu PED → chạy lại không SDC, giữ lại và gắn cờ.
  - Loại cứng: file hỏng, thiếu cặp, FreeSurfer/fMRIPrep lỗi không sửa được, đăng ký ảnh hỏng khi xem bằng mắt.
  - MRIQC: KHÔNG tự loại theo ngưỡng. **Chốt 2026-11-26: bỏ bước xem bằng mắt báo cáo MRIQC** (như Rutherford: MRIQC chỉ dùng tự động); outlier chỉ dùng để ưu tiên khi chọn ảnh và được ghi lại (`selection/qc_review.tsv`). Xem bằng mắt chuyển sang báo cáo fMRIPrep của subject có vấn đề (lỗi, Euler xấu, nhiều frame bị censor).
  - Motion (**cập nhật 2026-11-29**, thay quy tắc 240 s): XCP-D xử lý mọi run còn ≥ 60 s sạch; ngưỡng loại áp ở 02_features từ `qc/xcpd_qc.tsv`. Chính = ≤ 30% frame bị cắt (FD > 0.5 mm) VÀ ≥ 180 s sạch; covariate: clean_s, mean_fd_post_censoring, protocol. Độ nhạy: ≥ 240 s (mặc định XCP-D), ≥ 5 phút (Rutherford), mean FD chặt.
  - Euler: chỉ loại outlier cực đoan theo protocol, sau khi xem bằng mắt.
  - Vì AD chuyển động nhiều hơn: kiểm tra model không học motion (tương quan output với fd_mean, đánh giá trên tập motion-matched).

- **Pilot fMRIPrep bắt đầu 2026-11-26 09:52** (tmux `fmriprep-pilot`, 6 song song × 4 core × 16 GB, `--ignore slicetiming`). 16 subject (8 AD, 8 MCI) trong `selection/pilot.txt`, chọn ngẫu nhiên seed 42 theo cấu hình: Siemens MB TR 0.607 ×2, 0.788 ×1, Siemens SB ×1, GE SB ×2, GE MB (TR 1.5) ×2, Philips 48 lát TR 3 ×2, 36 lát TR 2.25, 51 lát TR 1.5, TR 6.02; ca khó sub-7021 (FD 1.08) và sub-5231 (Philips FD 3.7); sub-4679 (Philips phải chọn T1).
  - Lỗi đã sửa: filter fMRIPrep 25.2 chỉ nhận chuỗi; entity vắng mặt ghi `"<Query.NONE: 1>"`, run ghi `"01"`. Đã kiểm tra bằng `--boilerplate-only` (sub-6669 chọn đúng run-01). sub-6669 được xếp chạy lại sau hàng đợi.
  - 6 BOLD Siemens cũng thiếu PhaseEncodingDirection (như Philips) → chạy không SDC (vd sub-6665).
  - sub-6179 (test cũ) đã chạy CÓ slice timing → lượt chính thức phải chạy lại phần BOLD (FreeSurfer dùng lại).
  - Báo cáo MRIQC: `derivatives/mriqc/sub-*_{T1w,bold}.html` (thư mục gốc, không nằm trong `sub-*/`). Mục lục cần xem: `derivatives/mriqc/_qc_review.html`; ghi quyết định vào `selection/qc_visual.tsv`.
  - Cần xem sau pilot: thời gian/RAM, SDC Philips, % frame bị censor theo protocol (quyết định notch filter), lỗi FreeSurfer.
  - sub-10871, sub-10859, sub-6669 lỗi filter lúc 09:53 (trước khi sửa) → chạy lại 10:50 ở tmux `fmriprep-retry`.
  - Marker `logs/fmriprep/sub-6179.done` đổi thành `.done_test_with_stc` → lượt chính thức chạy lại sub-6179.
- **`01_preprocess/05_xcpd.sh`** (2026-11-26): XCP-D theo từng subject, `--mode none` với đủ tham số (CIFTI, 4S256Parcels, 36P, despike, FD 0.5, `--censor-between 0`, `--min-time 240`, censored, 0.01–0.08 Hz, không smoothing, run-wise FC, linc-qc). Mỗi container chỉ mount `fmriprep/sub-X` + `dataset_description.json`. `--follow`: tự chạy XCP-D cho subject vừa xong fMRIPrep, dừng khi fMRIPrep hết việc. `XCPD_MOTION_FILTER=notch` (12–18 bpm) chờ quyết định từ pilot. Chạy thử trên sub-6179 vào `$WORK_TMP/xcpd_test` (không lẫn output thật): **OK, 7 phút**. Timeseries 191 frame (6 bị censor) × 256 parcel (cột 1–200 = Schaefer, không parcel nào NaN), FC 256×256, ALFF 1×256. Tương quan FD–DVARS 0.63 → 0.07 sau denoise. **ALFF = Lomb-Scargle trên dữ liệu đã censor (không nội suy), 0.01–0.08 Hz** → review mục 5 xong.
  - Từ 2026-11-26 11:15: tmux `xcpd` chạy `05_xcpd.sh --follow` (3 job × 4 core) cho pilot.
- **Quy tắc motion chốt (2026-11-26, ĐÃ THAY 2026-11-29, xem dưới):** loại run còn < 240 s sạch (mặc định XCP-D `--min-time`) HOẶC > 30% frame bị cắt FD > 0.5 (Rutherford et al. 2026). Không dùng ngưỡng 5 phút của Rutherford vì 129/509 scan (toàn bộ là ADNI4, RID ≥ 10000; AD 33/114, MCI 96/395) chỉ dài 4.7–4.9 phút do protocol. Pilot: sub-4219 bị loại thêm (30.2%) → còn 12/16.
- **Pilot fMRIPrep xong 16/16, không lỗi** (2026-11-26, ~4.4–5.2 giờ/subject khi 9 song song × 4 core). XCP-D: 13 xong, 3 **bị loại vì < 240 s sạch sau censor FD > 0.5**: sub-5231 (Philips SB, FD TB 3.7 mm, còn 114 s), sub-10871 (GE MB, 166.5 s), sub-10776 (Philips SB 4.9 phút, 225 s — sát ngưỡng). Ghi là `logs/xcp_d/<sub>.excluded`, không phải `.failed`.
- **Phân tích pilot (2026-11-26)**, 16 subject:
  - fMRIPrep: 2.8–5.4 giờ/subject (trung vị 4.4) khi 9 song song × 4 core; không subject nào lỗi. Đĩa: fMRIPrep ~0.9–1.2 GB (Siemens MB ~3.9 GB), FreeSurfer ~0.3 GB, XCP-D 0.1–0.4 GB → ~2 GB/subject, ~1 TB cho 509 (còn trống 2.7 TB).
  - SDC: SyN fieldmap-less cho Siemens/GE có PED; "None" cho Philips (cả 8) và sub-6665 (Siemens không có PED), đúng như dự kiến. Đăng ký BOLD→T1: bbregister cả 16, không fallback. Slice timing: không áp dụng (đã chốt). Non-steady-state: 0–3 volume.
  - Euler (lh/rh orig.nofix): hầu hết −2 đến −40; cao nhất sub-6869 (−90/−60), sub-6854 (−60/−40), sub-5231 (−38/−58, đã bị loại vì motion) → người dùng xem bề mặt FreeSurfer trong báo cáo fMRIPrep của 6869, 6854.
  - Denoise: tương quan FD–DVARS 0.27–0.89 → −0.30–0.34. sub-7021 FD TB 0.91 do vài spike, sau censor 0.12 → dùng `mean_fd_post_censoring` (linc_qc) làm covariate thay vì FD thô.
  - Nhịp thở trong tham số motion: run TR ≤ 1.5 s có 21–68% công suất trans_y ở 0.2–0.3 Hz. Notch (lọc thử 0.2–0.3 Hz) giảm mean FD 10–60% nhưng % frame bị cắt chỉ đổi 0–1% (trừ sub-10871: 44 → 33%, vẫn > 30%). Đề xuất: **không bật notch** (định nghĩa FD giữ như nhau cho mọi protocol, vì TR 3 s không lọc được); hiệu ứng FD giả của MB hấp thụ bằng protocol trong ComBat/covariate.
- **ALFF tách khỏi XCP-D** (2026-11-26): hàm `compute_alff` của XCP-D tính Lomb-Scargle ở 486 tần số × từng grayordinate → ~11 giờ CPU cho run 973 volume (sub-6854 mất 6 giờ; 65 subject Siemens MB). XCP-D nay chạy `--skip alff`; `01_preprocess/05b_alff.py` tính ngay sau (trong container XCP-D) từ `desc-denoised_bold.dtseries.nii` + `outliers.tsv`: cùng công thức (khớp hàm XCP-D tới 1e-15 trên dữ liệu giả), chỉ tính tần số trong dải, vector hóa → **2–4 giây/subject**. Khác XCP-D 1 điểm: SD nhân cuối tính trên frame thật (XCP-D dùng chuỗi đã nội suy). So với ALFF XCP-D trên pilot: sub-6854 (không censor) trùng hoàn toàn; 4024/6665/10021 r ≥ 0.99 (parcel), ALFF mình thấp hơn 0.5–5%. Output: `*_stat-alff_desc-lomb_bold.tsv` (parcel) và `*_stat-alff_desc-lomb_boldmap.dscalar.nii`. ALFF dùng làm **node feature** (Aim 2).
- `05_xcpd.sh --follow` không còn chờ cả đợt (trước đó 9 subject bị kẹt sau sub-6854): có chỗ trống là nhận subject mới. `--alff sub-X` để chỉ tính lại ALFF.

- **Slice timing bổ sung (2026-11-28)**: bảng `MAYOADIRL_MRI_FMRI_NFQ_27Nov2026.csv` (ADNIGO/2/3) và `MRINFQ_27Nov2026.csv` (ADNI4) trong `$WORK/tables/`. `01_preprocess/03c_slicetiming.py --write` ghi 120 JSON BOLD (thay file, bỏ hard link, raw/ giữ nguyên; bản cũ ở `audit/slicetiming_backup/`, tổng hợp `audit/slicetiming_fill.tsv`, mỗi JSON có `SliceTimingSource`):
  - 92 run Philips lấy thẳng từ bảng (RID + SeriesNumber + giờ chụp ±120 s + số lát; giá trị = giờ trong ngày → trừ min).
  - 12 run Philips suy ra theo quy luật protocol (lát chẵn trước rồi lẻ, bước TR/n; đúng 98% của 1007 dòng Philips 48 lát TR 3 s); 6 run Siemens 49 lát suy ra theo interleaved Siemens (giống 135 subject Siemens 48 lát).
  - 10 run Philips ADNI4 MB (TR 1.5 s): bảng ghi 51 thời điểm khác nhau (đơn lát) → không dùng, fMRIPrep tự bỏ STC.
  - **Sửa TR**: 4 run ADNI2 Philips (sub-4171, 4219, 4229, 4237; 140 vol) JSON/NIfTI ghi TR 6.02158 s, bảng NFQ và protocol ADNI2 là 3 s → sửa cả JSON và pixdim[4]. Kết quả pilot cũ của sub-4219 không dùng được.
  - Bảng NFQ có cột `OVERALLQC` (QC của Mayo) để đối chiếu với MRIQC sau.
- **Chạy toàn bộ (2026-11-28 11:59)**: tmux `adni:fmriprep` (508 subject, 9 × 4 core, STC bật) và `adni:xcpd` (`--follow`, 2 job). Pilot (chạy không STC) chuyển sang `derivatives/_pilot_nostc/` và chạy lại (FreeSurfer dùng lại); riêng sub-10776 giữ nguyên (không có SliceTiming, đã bị loại vì motion).

- **Đổi quy tắc motion (2026-11-29)**: lượt chạy toàn bộ cho thấy ngưỡng 240 s loại lệch ADNI4: scan ~290 s nên 240 s ≡ chỉ được cắt ≤ 17% (ADNI3 ~590 s: 59%); 6/37 subject đầu (toàn ADNI4) bị loại, AD 4/13. `--min-time 240` của XCP-D không có trích dẫn trong help (chỉ "default 240 (4 minutes)"); quy ước từ Van Dijk 2010 (FC ổn định ~5 phút), Birn 2013 (reliability tăng tới 9–13 phút). Nay: `05_xcpd.sh` dùng `--min-time 60` (`XCPD_MIN_TIME`), `.done` ghi `censored=` và `clean_s=`; `.excluded` chỉ khi < 60 s. `01_preprocess/05c_xcpd_qc.py` → `$WORK/qc/xcpd_qc.tsv` (status, protocol, TR, stc_applied, n_retained, frac_censored, clean_s, mean_fd, mean_fd_post_censoring, pass_main / pass_240s / pass_5min). Chạy lại XCP-D cho 6 subject đã bị loại theo 240 s (log cũ ở `logs/xcp_d/_old240/`). XCP-D ghi `ConfigurationHash` vào `derivatives/xcp_d/dataset_description.json` và từ chối chạy khi tham số đổi → đã đổi hash fd99c26b → b78cae98 (bản cũ `audit/xcpd_dataset_description_hash_fd99c26b.json`). Subject chạy trước với `--min-time 240` có output y hệt (min-time chỉ quyết định có xử lý run hay không); hash cũ ứng với 240 s.

- **Hết quota (2026-12-02)**: user thupnm chạm 500 GB khoảng 09:00 → fMRIPrep không ghi được file trung gian, 10 subject treo/lỗi (`FileNotFoundError …result_*.pklz`), công cụ của Claude cũng không ghi được output. Xử lý 15:10: dừng hàng đợi, xóa `derivatives/_pilot_nostc/` (25 GB, không cần so sánh STC) và work dir của job hỏng (18 GB), chạy lại hàng đợi `adni:fmriprep2` (10 job, 346 subject còn lại gồm 19 lỗi), `adni:xcpd2` (`--follow`); xóa BOLD thể tích MNI của 163 subject đã xong XCP-D (198 GB, log `logs/xcp_d/_dropped_volume.log`). Sau đó dùng 279 GB.

- **Hậu quả quota (2026-12-02 20:45)**: quota đầy lúc 09:21; FreeSurfer của các subject đang chạy ghi ra file 0 byte (vd `surf/rh.white`, `mri/transforms/talairach.m3z`, 09:21–09:32) → chạy lại thì lỗi `ERROR: reading ../surf/rh.white` (sub-2351, 2389, 2403). 8 subject có bước FreeSurfer chạy trong lúc đầy quota (sub-2324, 2351, 2357, 2373, 2389, 2391, 2396, 2403) → chạy lại TỪ ĐẦU (`selection/rerun_quota.txt`, tmux `adni:fmriprep-fix`, 2 job; hàng đợi chính giảm còn 8 rồi tự trả về 10 khi xong). FreeSurfer/output/log cũ cách ly ở `work/_quota_corrupt/` (xóa khi chạy lại xong). sub-2180, 2233 xong FreeSurfer trước 09:21 → giữ.

- **XCP-D dừng 2026-12-03 21:44 → 12-05 21:09**: lệnh `tmux kill-window` (không có `-t`) gửi vào `fmriprep-fix` đã đóng cửa sổ active `xcpd2` cùng vòng `--follow`. fMRIPrep không bị ảnh hưởng. Chạy lại `adni:xcpd2` (2 job) xử lý tồn đọng ~97 subject; `status.sh` nay cảnh báo khi vòng `--follow` không chạy.

- **Kiểm tra lần khám + chẩn đoán (2026-12-06)**, `01_preprocess/03d_visit_dx.py` (bảng mới trong `tables/`: DXSUM, PTDEMOG, REGISTRY 05Dec2026, ADNIMERGE2 R package). JSON ẩn danh nên khớp ảnh với bảng Mayo `MRIQC_27Nov2026.csv` theo RID + SeriesNumber + giờ chụp (T1 lệch tới ~5 phút, BOLD < 2 phút); chẩn đoán = DXSUM gần ngày chụp BOLD nhất (≤ 180 ngày). Output `$WORK/audit/{visit_match,dx_check,cn_dx_check,extra_candidates}.tsv`.
  - BOLD đã chọn: 489/509 ở lần sc/scmri (baseline), 1 m120, 19 có 2 ứng viên cùng series/giờ. T1 cùng ngày BOLD 506/509 (ngoại lệ: sub-10147 T1 sớm 2 tuần; **sub-2403 T1 muộn 7 tháng → chọn sai, cần chọn lại**; sub-2373 không thấy T1 trong bảng).
  - Nhãn: AD 114/114 đúng. MCI 389/395 đúng; **sub-6863 là AD** (DXSUM bl, 40 ngày sau chụp); 5 subject không có chẩn đoán trong ±180 ngày (sub-2133, 2138, 2373, 2403, 6055). CN (theo RID, chưa giải nén): 634/638 là CN ở lần chụp sớm nhất, 4 không có chẩn đoán.
  - CN: 2 tarball `cn_bids_one` (380 sub) + `cn_bids_two` (269 sub), đọc hết không lỗi, 11 sub trùng giữa 2 file → 638 RID, không trùng AD/MCI.
  - Ứng viên tải thêm (RID chưa có, BOLD+T1 cùng ngày, chẩn đoán MCI/AD ở ≥1 lần chụp): 350 RID (lần sớm nhất: 84 AD, 266 MCI; 132 RID có ít nhất 1 lần chẩn đoán AD). 641 RID mới có BOLD+T1, 292 là CN.
  - Tiên lượng (MCI đang có, 389): theo dõi ≥ 3 năm 147; chuyển AD trong 3 năm 46; chuyển AD bất kỳ lúc nào 74.

- **Tải thêm AD/MCI (chốt 2026-12-06)**: lấy 350 RID mới (`01_preprocess/03e_export_extra.py` → `$WORK/exports/extra_scans_20261206.csv` + README, gửi khoinguyen). Mỗi người 1 lần chụp cho chẩn đoán (`use=diagnosis`, ưu tiên lần chụp lúc AD: 119 AD + 231 MCI), các lần khác (`use=other`, 653) cho tiên lượng/theo thời gian/độ nhạy. Ước tính sau QC ~200 AD / 580 MCI / 600 CN. Không cân bằng 3 nhóm bằng visit khác; model: nested CV chia theo RID + phân tầng, loss có trọng số theo nhóm, balanced accuracy/AUC/macro-F1, phân tích phụ trên tập ghép cặp tuổi/giới. Yêu cầu BIDS có `ses-`. 124/350 lần chẩn đoán có series tên "fcMRI" (chủ yếu ADNI3 Philips: hiện có 1, thêm 79) — có lẽ DB lab không gán raw_fMRI.

- **Lấy thêm lần chụp AD khác của AD đang có (chốt 2026-12-06, người dùng quyết định lấy hết)**: 114 lần chụp, 63 người, chẩn đoán lúc chụp vẫn AD (`$WORK/exports/extra_scans_20261206_ad_existing_followup.csv`; trung vị 12.8 tháng sau lần đang dùng, ≤ 14 tháng 71 lần, 4 lần đổi phase). Dùng cho chẩn đoán với: chia fold theo RID, trọng số 1/số lần chụp của người đó, tập test 1 lần/người (baseline) hoặc trung bình theo người; báo cáo cả phân tích chính 1 lần/người. Độ nhạy: giới hạn ≤ 14 tháng (cột `months_from_selected`). Cần BIDS có `ses-`, tarball riêng, chạy fMRIPrep riêng từng lần khám (không gộp T1 các lần).

- **Chọn ảnh CN (2026-12-09)**: MRIQC CN xong (1154/1155, chỉ sub-6264 lỗi). Chạy lại `02_audit.py` (inventory 1155 subject; AD/MCI chỉ khác ở TR 4 subject và SliceTiming đã bổ sung) và `03_mriqc.sh group`; bản cũ ở `audit/_backup_20261209/` (gồm cả `selection/`, `filters/`). `03b_select.py` nay **giữ nguyên subject đã chọn** (`selection/frozen_selection.tsv`, 509 AD/MCI, tạo từ manifest cũ): ngưỡng outlier tính lại trên toàn bộ 1155 subject theo lớp protocol, nhưng ảnh/filter của subject đã chọn không đổi; `frozen_diff.tsv` ghi subject mà ngưỡng mới sẽ chọn khác → **0 subject** (mọi nhóm thực chất cùng một quy tắc). Subject mới chọn ghi vào `selection/subjects_fmriprep_new.txt` (`subjects_fmriprep.txt` giữ nguyên). Kết quả CN: **636 chọn**, 2 loại (sub-10042, sub-10244: BOLD < 4.5 phút); protocol BOLD CN: Siemens MB 253, Siemens SB 228, GE SB 71, Philips SB 71, GE MB 13; ảnh được chọn có outlier cần xem: 89 CN (27 nặng).
  - **SliceTiming CN (ghi 2026-12-09)**: `03c_slicetiming.py --write --list selection/subjects_fmriprep_new.txt` → 80 BOLD (mọi run của CN được chọn): 45 từ bảng NFQ, 11 suy theo quy luật (9 Philips, 2 Siemens 49 lát), 24 không STC (23 Philips ADNI4 MB + sub-10046 Siemens MB: JSON thiếu trường MB, không khớp bảng; 9 kiểu SliceTiming khác nhau ở Siemens MB 64 lát nên không chép được). Sửa TR 6.02158 → 3 s cho 4 CN ADNI2 Philips (sub-4213, 4225, 4262, 4270). Bảng `audit/slicetiming_fill_new.tsv`, JSON cũ ở `audit/slicetiming_backup/`. Script nay nhận multiband qua " MB " trong SeriesDescription hoặc TR < 1 s; MB không khớp bảng → không STC.
  - **Sửa lớp protocol Philips MB (2026-12-09)**: Philips ADNI4 MB (TR 1.5 s) JSON không có `MultibandAccelerationFactor` (chỉ `ParallelReductionFactorOutOfPlane`) → trước bị xếp vào `Philips_SB`. `02_audit.py` nay nhận MB giống 03c (MBAF/PRFOOP > 1, " MB " trong SeriesDescription, TR < 1 s) → 35 BOLD đổi sang MB (33 Philips, 2 Siemens). Chạy lại 03b: **không subject nào đổi ảnh** (`frozen_diff` 0, danh sách CN không đổi). Lớp BOLD được chọn: Philips_MB 33 (AD 2, CN 23, MCI 8), Philips_SB 142. `xcpd_qc.tsv`: Philips_MB = đúng 10 run AD/MCI không STC. **Chốt ComBat**: một biến batch protocol/scanner (lớp nhỏ như GE_MB ~30 gộp với lớp gần nhất), bảo toàn chẩn đoán/tuổi/giới; `stc_applied` không đưa vào ComBat (trùng Philips_MB), chỉ dùng cho phân tích độ nhạy. Backup trước sửa: `audit/_backup_20261209/*_before_mbfix*`.
  - **fMRIPrep CN xếp nối tiếp (2026-12-09 22:10)**: AD/MCI tăng lại 8 job; tmux `adni:fmriprep_cn` chạy `01_preprocess/04b_fill_queue.sh subjects_fmriprep_new.txt subjects_fmriprep.txt`: khi AD/MCI hết subject chờ thì mỗi slot trống được lấp bằng 1 CN, tổng container ≤ `logs/fmriprep/_max_jobs` (8) → không slot trống lúc chuyển đợt, và luôn có container fMRIPrep nên `05_xcpd.sh --follow` không tự dừng (vẫn có guard mở lại ở `adni:xcpd3`). 636 CN ~3 tuần (xong khoảng đầu 1/2027), thêm ~700 GB.
  - Máy dùng chung (2026-12-09): đồng nghiệp cần CPU cho app → fMRIPrep giảm 10 → 7 job (`kill -USR1/-USR2 <pid xargs>`; `pkill -x xargs` không khớp được). App đó đo được chỉ ~0.05 core trung bình.

Việc tiếp theo (cập nhật 2026-12-11; preprocess CN dự kiến xong ~24–25/12, features tự tính theo):
A. Trong lúc chờ CN:
  1. ✅ (2026-12-13) Ma trận khoảng cách: `02_features/04_atlas_distance.py` → `features/atlas/` (distance.npy 200×200 mm, centroids.tsv, same_network/same_hemi/network_pair.npy cho biến cặp mạng). Tâm parcel từ bảng CBIG `Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.csv` (số nguyên mm, `atlases/schaefer_mni/`), tên/thứ tự khớp 200/200 với parcels.tsv. Khoảng cách 7.5–165 mm (trung vị 82); FC trung bình ~ khoảng cách r = −0.37.
  2. ✅ (2026-12-13) `02_features/05_build_dataset.py --name <tên> --query "<cờ>" --groups cn,mci,ad` → `$WORK/datasets/<tên>/` (subjects.tsv + fc/mind.npy n×200×200, alff/reho.npy n×200, meta.json ghi query, số theo nhóm, git commit, mtime qc_final). Bảng QC là nguồn duy nhất chọn subject; đổi tiêu chí = chạy lại với query khác. Script kiểm tra NaN FC khớp n_missing_parcels, MIND không NaN. Lúc tạo: `main` (pass_all) = 559 (CN 120, MCI 349, AD 90); thử query dự phòng thiếu ≤ 2 parcel = 580. Chạy lại 03_qc_final.py trước khi gom.
  3. Code normative model (Aim 1): Ridge/MLP theo cạnh, cross-fitting 5 fold, residual chuẩn hóa, ComBat (protocol) fit trong fold; chạy thử trên CN đã có để gỡ lỗi.
  4. OASIS (validation ngoài): đăng ký/tải sớm vì mất thời gian. Hỏi khoinguyen: đợt AD/MCI bổ sung (350 RID), sub-6264, sub-10042/10244.
B. Khi CN xong: chạy lại 05c + 03_qc_final; chốt ngưỡng Euler + xem bằng mắt (sub-6746 trước); kiểm tra tỉ lệ thiếu parcel ở CN → quyết định fallback; chốt mẫu, flowchart, Table 1; kiểm tra batch effect FC/MIND theo protocol trước/sau ComBat.
C. Aim 1: fit normative trên CN pass_all, đánh giá (R² theo cạnh), residual cho MCI/AD, kiểm tra AD lệch nhiều hơn MCI.
D. Aim 2 (hướng 1): Graph Transformer attention gate theo độ lệch + baseline (LR, SVM, XGBoost, GCN, GAT, BrainNetCNN, Graph Transformer edge-biased = Aim 2 cũ), nested CV; normative + ComBat phải fit lại trong mỗi training fold (tránh rò rỉ). Ablation FC / +MIND / +residual bias / +residual gate / normative trong mạng vs cố định.
D2. (Sau D) Hướng phụ: cross-attention MIND↔FC, cùng fold và metric với D.
E. Aim 3 diễn giải; validation OASIS.
(Hoãn đến khi có đợt bổ sung AD/MCI) Sửa `00_extract.sh` nhận tên tarball tùy ý và `01_merge_bids.sh` tách nhãn nhóm khỏi tên thư mục.

Lưu ý dữ liệu ADNI: Claude chỉ đọc metadata (tên file, JSON, bảng), không đọc nội dung ảnh.

## 7. Nguồn tham khảo chính

- Pipeline ADNI rs-fMRI: https://arxiv.org/abs/2602.03278 (code: github.com/mandymejia/ADNI_fMRI_protocol)
- MIND: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10400419/ và https://github.com/isebenius/MIND
- fMRIPrep: https://fmriprep.org/en/stable/usage.html
- XCP-D: https://xcp-d.readthedocs.io/en/latest/

- **Kiểm tra FC/ALFF từ XCP-D (2026-12-09)**: FC `*_stat-pearsoncorrelation_relmat.tsv` = Pearson trên `stat-mean_timeseries.tsv` (chỉ frame giữ lại sau censor, đã denoise 36P + lọc): tính lại trên 4 subject khớp tới 1e-7. Parcel có coverage ≤ 0.5 (`--min-coverage 0.5`) → timeseries, FC (cả hàng/cột) và ALFF (05b) đều NaN, nhất quán. 480 subject: 452 đủ 200 parcel; 28 thiếu ≥ 1 parcel (18 thiếu 1, 5 thiếu 2, …), hay gặp nhất RH/LH_Cont_Cing_1/2 (vỏ cingulate); **sub-6746 (AD, GE SB) thiếu 10 parcel** (LH_Vis_6, LH_Default_PHC_1 coverage 0) → xem báo cáo fMRIPrep (mask/đăng ký). Cần chốt xử lý parcel NaN cho graph 200 node (loại subject / impute).
- **MIND (đọc code isebenius/MIND + Sebenius 2023 Nat Neurosci, PMC10400419)**: `compute_MIND(surf_dir, ['CT','MC','Vol','SD','SA'], parcellation, filter_vertices=...)` đọc `surf/?h.{thickness,curv,volume,sulc,area}` và `label/?h.<parcellation>.annot`; z-score từng đặc trưng trên toàn não rồi KL đa chiều k=1 (đối xứng, kẹp ≥ 0), MIND = 1/(1+KL). Không cần FreeSurfer lúc chạy. Bài báo dùng FS 5.3/6.0, parcellation DK/DK-318/HCP (không có Schaefer, không có FS 7). Khác biệt cần lưu ý: (1) bài báo bỏ vertex CT/Vol/SA = 0 nhưng code mặc định `filter_vertices=False` → **phải đặt True** (cũng loại vertex medial wall khỏi z-score); (2) tự tạo `?h.Schaefer2018_200Parcels_7Networks_order.annot` cho từng subject (mri_surf2surf từ fsaverage, dùng FreeSurfer 7.3.2 trong image fMRIPrep), đặt trong thư mục riêng (symlink surf/, không ghi vào freesurfer/); region "Background+FreeSurfer_Defined_Medial_Wall" tự bị bỏ; (3) Vol: code dùng `?h.volume`, bài báo mô tả thickness × area. Schaefer 200 (~650 vertex/parcel trên mesh native) cùng cỡ DK-318 → hợp lý nhưng chưa được tác giả kiểm chứng → chạy thử vài subject, kiểm tra parcel đủ vertex.
- **Tính features (bắt đầu 2026-12-09 23:10, song song preprocess)**: tmux `adni:features` = `02_features/02_mind.sh --follow` (2 job × 1 core), lặp 30 phút. Output `$WORK/features/`:
  - `01_fc_alff.py`: `fc/<sub>.npy` (200×200 Pearson r, chưa Fisher z, chéo NaN, parcel coverage ≤ 0.5 NaN; script kiểm tra NaN FC khớp coverage), `alff.tsv`, `reho.tsv`, `coverage.tsv`, `fc_alff_index.tsv` (n_missing_parcels), `parcels.tsv` (thứ tự Schaefer 200 = XCP-D). 480 subject: 452 đủ 200 parcel.
  - MIND: `mind/<sub>.npy` (200×200, cùng thứ tự, chéo NaN) + `<sub>_qc.json` (vertex/parcel sau lọc, min/mean/max). Annot `?h.Schaefer2018_200Parcels_7Networks_order.annot` fsaverage từ CBIG (GitHub ThomasYeoLab/CBIG, FreeSurfer5.3/fsaverage/label; tên + thứ tự khớp 200 parcel XCP-D) ở `$WORK/atlases/schaefer_fsaverage/`, chiếu sang subject bằng `mri_surf2surf` (FS 7.3.2 trong image fMRIPrep) vào `features/mind_work/<sub>/label/` (surf/ là symlink, không ghi vào freesurfer/). Code `$WORK/tools/MIND` commit 0d33445 (2024-03-12), `filter_vertices=True`, 5 đặc trưng CT/MC/Vol/SD/SA. ~2.7 phút/subject. Thử 2 subject: đủ 200 parcel, parcel nhỏ nhất 214–269 vertex (trung vị ~1040), MIND 0.04–0.34 (TB 0.12–0.13), đối xứng; cặp đối xứng hai bán cầu cao hơn (0.18 vs 0.13); MIND giữa 2 người r = 0.60; MIND–FC cùng người r = 0.09.
- **Parcel thiếu tín hiệu (chốt 2026-12-09)**: phân tích chính loại subject có ≥ 1 parcel (trong 200) coverage ≤ 0.5. Hiện AD 8/110 (7%), MCI 20/370 (5%). Quy tắc dự phòng đặt trước (khi CN xong): nếu tỉ lệ loại ở một nhóm > 10% hoặc chênh giữa các nhóm rõ rệt → giữ subject thiếu ≤ 2 parcel và che node thiếu (attention mask) / bù trung bình fold train; vẫn loại subject thiếu ≥ 3 parcel.
- **Các paper dùng MIND (tìm 2026-12-09)**: Montagnese 2025 Alz Dement (PMC12741943; normative MIND UK Biobank 35k → NACC, HCP-MMP 360, FS 6.0.1/7.2, PCNtoolkit HBR, site random effect, không ComBat, Euler > 2 MAD loại); Zeng 2026 Psychol Med ADHD (DK-308, kiểm tra Schaefer-400 r ≈ 0.995, FS 8.0, ComBat); Lu 2025 J Headache Pain (MIND + FC trên Schaefer-400, FS 7.4.1, fMRIPrep); Li 2026 Front Hum Neurosci (MIND + FC, coupling SDI, FS 7.4.1); Wu 2026 Brain Res Bull (MIND trong AD, ADNI 219 AD/219 CN; không đọc được Methods). Các bài đều dùng 5 đặc trưng + z-score toàn não + KL đối xứng + 1/(1+KL) như Sebenius; không bài nào nêu rõ filter vertex 0 hay k. Schaefer và FreeSurfer 7–8 đã được dùng rộng rãi.
- **Loại 6 MCI sau đối chiếu lần khám (chốt 2026-12-09)**: sub-2133, 2138, 2373, 2403, 6055 (không có chẩn đoán DXSUM trong ±180 ngày; 2373, 2403 còn có T1 không cùng ngày BOLD, 2403 không có T1 cùng ngày trong dữ liệu) và sub-6863 (sc 2020-03-09 MCI → chụp 2020-08-20 → bl 2020-09-29 AD: nhãn không rõ, không đổi sang AD). Đã chạy xong fMRIPrep/XCP-D (phát hiện sau khi chạy), giữ output, loại ở bước phân tích; danh sách `$WORK/selection/excluded_review.tsv` (qc_final phải đọc file này). Cỡ mẫu trước QC motion: **AD 114, MCI 389, CN 636**; ước tính sau QC (tỉ lệ đạt hiện tại AD 86%, MCI 94%): AD ~98, MCI ~364, CN ~590.
- **Tập train normative — ĐỔI (chốt 2026-12-09, thay quyết định 2026-12-06 bên dưới)**: train trên **mọi CN có nhãn CN lúc chụp** (sau QC), KHÔNG bỏ 64 người về sau chuyển MCI/AD, không làm phân tích độ nhạy cho việc này. Lý do: biết ai chuyển bệnh phụ thuộc thời gian theo dõi (306 CN theo dõi < 2 năm, chủ yếu ADNI4) → bỏ người chuyển bệnh đã biết làm tập train "sạch" lệch theo phase/protocol; CN nào cũng lẫn tiền lâm sàng; nhãn lúc chụp nhất quán với MCI/AD. Cross-fitting 5 fold vẫn cho residual out-of-fold của 64 người này (dùng được cho tiên lượng). Loại 2 CN BOLD < 4.5 phút (sub-10042 4.17 phút, sub-10244 4.36 phút; ADNI4 Siemens MB chụp dừng sớm, 412/431 trên 482 vol) theo quy tắc lọc thô, giữ nguyên.
- **Bộ CN và tập train normative (chốt 2026-12-06, phần tập train đã thay bằng mục trên)**: 638 RID CN (cn_bids_one + cn_bids_two), 634 có chẩn đoán CN lúc chụp. **Tiền xử lý cả 638**, lọc lúc train: bỏ **64 người về sau chuyển MCI/AD** khỏi tập train normative (giữ làm nhóm "CN chuyển bệnh" cho tiên lượng; thời gian từ lần chụp tới lần MCI/AD đầu: trung vị 3.0 năm, ≤ 1 năm 14, 1–3 năm 17, 3–5 năm 11, > 5 năm 22; 5 người về sau AD; 4 người lần khám cuối lại là CN). Giữ 306 người theo dõi < 2 năm; độ nhạy chỉ dùng CN theo dõi đủ lâu. CN đi fMRIPrep ngay sau AD/MCI hiện tại, trước bộ AD/MCI tải thêm.
- **Giải nén CN (2026-12-06 21:24)**: 2 tarball cùng thư mục gốc `cn_bids/` (11 RID có ở cả hai) → `00_extract.sh <nhóm> [tên tarball]` nay bỏ thư mục gốc và giải vào `raw/<tên tarball>/` (`raw/cn_bids_one`, `raw/cn_bids_two`), tmux `adni:extract_cn`. So sánh 11 RID trùng trước khi gộp BIDS.
- **Gộp BIDS CN (2026-12-06 22:40)**: giải nén xong 21:49 (`raw/cn_bids_one` 380 sub/60 GB, `raw/cn_bids_two` 269 sub/35 GB, hợp = 638 RID, khớp danh sách). 11 RID có ở cả hai (4026, 4150, 4213, 4357, 4449, 4485, 6184, 6404, 6670, 6925, 7123): cùng buổi chụp, T1 giống hệt (SeriesNumber, giờ, kích thước), **mỗi tarball 1 series BOLD khác nhau** (2 lần rs-fMRI trong buổi; sub-4213, 6404 chỉ có BOLD ở cn_bids_two). `01_merge_bids.sh <nhóm> [tên nguồn]` + `01b_merge_runs.py`: giữ cả 2 BOLD, đánh `run-01/02` theo SeriesNumber, 03b chọn run tốt hơn. bids/ = 1155 subject (122 AD, 395 MCI, 638 CN); danh sách `selection/subjects_cn.txt`.
- **MRIQC CN bắt đầu 2026-12-06 22:42**: tmux `adni:mriqc_cn`, 3 job (song song với fMRIPrep AD/MCI 10 job); tăng job khi fMRIPrep vơi. Lưu ý `pkill -USR1 -x xargs` tác động MỌI xargs (cả hàng fMRIPrep) → dùng `pkill -USR1 -f "xargs.*03_mriqc"`.
- **Bảng QC cuối (2026-12-10)**: `02_features/03_qc_final.py` → `$WORK/qc/qc_final.tsv`, mỗi subject trong manifest (1155) một dòng, không xóa ai; chạy lại bất cứ lúc nào (chưa xong = pending). Trước đó chạy `03d_visit_dx.py` (nay gán ngày chụp + chẩn đoán cho cả CN; backup `audit/_backup_20261210/`, dòng AD/MCI giống hệt) và `05c_xcpd_qc.py` (nay đọc cả `subjects_fmriprep_new.txt`). Cột: phase (MRIProtocolPhase), protocol, hãng, TR, stc_applied, SDC (báo cáo fMRIPrep), ngày chụp, chẩn đoán lúc chụp, tuổi (PTDOB tháng/năm, ngày 15), giới, học vấn, motion, parcel thiếu, Euler lh/rh (= 2 − 2·SurfaceHoles trong aseg.stats), MIND. Cờ: `base_ok` (đã chọn, không trong excluded_review, nhãn = chẩn đoán lúc chụp ≤ 180 ngày), `motion_ok`, `coverage_ok`, `pass_fmri`, `pass_smri` (MIND xong, không trong `qc/euler_exclude.tsv`), `pass_all`, `exclusion_reason`. Chọn subject cho từng phân tích = lọc trên bảng lúc phân tích.
  - Kết quả lúc tạo: AD pass_all 90/114 (motion 16, thiếu parcel 8), MCI 349/395 (motion 23, thiếu parcel 20, review 6). CN: 4 không có chẩn đoán trong ±180 ngày quanh ngày chụp (sub-10256, 6210, 6980, 7017) → `base_ok` = False theo quy tắc "CN lúc chụp" (như 5 MCI).
  - Euler: `euler_z_protocol` (median/MAD trong lớp protocol), `euler_review` = z < −3 chỉ là danh sách xem bằng mắt, TẠM, chốt ngưỡng khi đủ CN. Phân bố lệch nên z < −3 gắn cờ 38/518; cực đoan nhất sub-6746 (−392/−240, cũng thiếu 10 parcel), sub-10504, sub-6964. Loại thật chỉ khi ghi vào `qc/euler_exclude.tsv` sau khi xem. **Người dùng chốt: đợi đủ CN (~26–27/12) mới chốt ngưỡng và xem bằng mắt.**
  - `02_mind.sh --follow` đang chạy nên chưa gắn 05c + 03_qc_final vào vòng lặp (sửa script bash đang chạy dễ hỏng); chạy tay hoặc gắn khi vòng hiện tại dừng.
- **Docker daemon khởi động lại (2026-12-13 13:09:45)**: unattended-upgrade nâng docker-ce/containerd cùng ngày → daemon restart, giết mọi container: 9 fMRIPrep CN (sub-10317, 10320, 10323, 10324, 10325, 10330, 10331, 10333, 10337) và XCP-D sub-10312 → `.failed`. Không có file FreeSurfer 0 byte (5 đã xong recon-all, 4 dở) → chạy tiếp từ work dir. `04b_fill_queue.sh` đọc danh sách một lượt nên không tự quay lại subject lỗi: 19:5x chạy `04_fmriprep.sh --retry-failed` (FMRIPREP_JOBS=2) ở `adni:fmriprep_retry`, tạm hạ `_max_jobs` 9 → 7 (tự trả về 9 khi xong), XCP-D sub-10312 chạy tay ở `adni:xcpd_retry`. Nguy cơ lặp lại: cần admin tắt tự restart docker khi upgrade (hoặc loại docker khỏi unattended-upgrade).
- **Tìm tài liệu hướng kiến trúc mới (2026-12-12; người dùng chốt hướng 1 cùng ngày, hướng 2 làm thử, xem mục 1 và 3)**: hướng 1 = normative (nhánh chỉ học trên CN, MIND/khoảng cách/tuổi/giới → FC kỳ vọng + phương sai) huấn luyện cùng Graph Transformer, độ lệch điều khiển attention; hướng 2 = cross-attention MIND–FC (phụ). Pipeline 2 bước hiện tại = Aim 1 + baseline.
  - Đã có: normative deep (AE/VAE/ACVAE/NormVAE, AD: arXiv 2211.08982, 2110.04903, 2602.08077; Transformer normative sMRI 2212.04984; graph VAE normative cho MCI→AD 2203.04725; FUNCOIN normative từng cạnh FC); end-to-end CVAE + discriminator nhưng chỉ dùng điểm lệch, không classifier, 100 ROI fMRI ADNI/OASIS (FAAE 2411.10570); normative → classifier 2 bước, sMRI + FC 17 mạng, ABIDE (NormMoX 2611.03349: AUROC 0.728, bản fine-tune cùng lúc 0.711 → train cùng lúc không tự động tốt hơn). Hướng 2: cross-attention SC–FC cho AD đã nhiều (CT-GAN, HGTrans, DCMAT, BrainSymphony) nhưng đều DTI; chưa thấy MIND.
  - Chưa thấy: độ lệch normative điều khiển attention của graph transformer; nhánh normative (chỉ CN) + classifier graph huấn luyện cùng; normative FC từng cạnh có điều kiện theo cấu trúc (MIND) rồi dùng residual phân loại AD.
  - Giới hạn: web + PubMed, chưa duyệt trực tiếp kỷ yếu MICCAI/IPMI, IEEE Xplore, Scopus.
