# -*- coding: utf-8 -*-
"""Ba sơ đồ kiến trúc (vẽ vector bằng reportlab) dùng trong báo cáo: toàn hệ, bên trong Bridge + CFM, train Stage 2.
Tọa độ theo khung rộng 600 đơn vị, gốc ở góc trên trái. Kích thước vào/ra khớp train_bridge.py (kiểm 17/12/2026).
Cần font "Body" và "BodyB" (hoặc tên truyền vào) đã đăng ký."""
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import Flowable

MAU = {   # loại: (nền, viền, chữ đậm, chữ phụ)
    "train": ("#EEEDFE", "#534AB7", "#26215C", "#534AB7"),   # khối mình tự train
    "san":   ("#EFEFEF", "#878787", "#2C2C2C", "#5E5E5E"),   # có sẵn (đóng băng) hoặc dữ liệu
    "loss":  ("#FAEEDA", "#BA7517", "#412402", "#854F0B"),   # loss
}


class SoDo(Flowable):
    def __init__(self, cao, ve, rong_pt, font="Body", dam="BodyB"):
        super().__init__()
        self.k = rong_pt / 600.0
        self.cao, self.ve, self.font, self.dam = cao, ve, font, dam
        self.hAlign = "CENTER"

    def wrap(self, aw, ah):
        return 600 * self.k, self.cao * self.k

    def draw(self):
        self.canv.saveState()
        self.canv.scale(self.k, self.k)
        self.ve(self)
        self.canv.restoreState()

    # ---- nét cơ bản (y tính từ trên xuống) ----
    def chu(self, x, y, s, dam=False, co=12, mau="#5E5E5E", giua=True):
        """Chữ căn giữa tại (x, y); 'd̂' vẽ tay dấu mũ vì font không ghép đúng dấu tổ hợp."""
        c, f = self.canv, self.dam if dam else self.font
        tran = s.replace("\u0302", "")
        x0 = x - stringWidth(tran, f, co) / 2 if giua else x
        yb = self.cao - y - co * 0.35
        c.setFillColor(HexColor(mau))
        c.setStrokeColor(HexColor(mau))
        c.setFont(f, co)
        c.drawString(x0, yb, tran)
        truoc = ""
        for ch in s:
            if ch == "\u0302":
                tam = x0 + stringWidth(truoc, f, co) - stringWidth(truoc[-1], f, co) / 2
                c.setLineWidth(0.8)
                dinh = yb + co * 0.92
                c.line(tam - 2.6, dinh - 2, tam, dinh)
                c.line(tam, dinh, tam + 2.6, dinh - 2)
            else:
                truoc += ch

    def hop(self, x, y, w, h, loai, *dong):
        """dong: 1 dòng = tiêu đề; các dòng sau = phụ. Dòng bắt đầu '#' = tiêu đề thêm."""
        nen, vien, dam, phu = MAU[loai]
        c = self.canv
        c.setFillColor(HexColor(nen))
        c.setStrokeColor(HexColor(vien))
        c.setLineWidth(0.7)
        c.roundRect(x, self.cao - y - h, w, h, 4, stroke=1, fill=1)
        b = 19
        y0 = y + h / 2 - b * (len(dong) - 1) / 2
        for i, s in enumerate(dong):
            td = i == 0 or s.startswith("#")
            self.chu(x + w / 2, y0 + i * b, s.lstrip("#"), td, 13.5 if td else 12, dam if td else phu)

    def noi(self, *diem):
        """Đường gấp khúc có đầu mũi tên ở điểm cuối."""
        c = self.canv
        c.setStrokeColor(HexColor("#5E5E5E"))
        c.setLineWidth(1.1)
        for (x1, y1), (x2, y2) in zip(diem, diem[1:]):
            c.line(x1, self.cao - y1, x2, self.cao - y2)
        (x1, y1), (x2, y2) = diem[-2:]
        if x1 == x2:
            g = 5 if y2 > y1 else -5
            dau = [(x2 - 3.5, y2 - g), (x2 + 3.5, y2 - g)]
        else:
            g = 5 if x2 > x1 else -5
            dau = [(x2 - g, y2 - 3.5), (x2 - g, y2 + 3.5)]
        for xd, yd in dau:
            c.line(xd, self.cao - yd, x2, self.cao - y2)


def _tong_the(s):
    s.hop(0, 0, 600, 40, "san", "Audio tiếng Việt, 16 kHz")
    s.noi((180, 40), (180, 86)); s.noi((500, 40), (500, 86))
    hang = [(88, "san", "PhoWhisper (small hoặc large)", "Nghe và chép lời"),
            (190, "san", "Dịch máy: NLLB-600M hoặc VinAI-Translate", "Beam search"),
            (292, "san", "NLLB-600M, lượt chạy ép trên câu Anh", "Lấy vector h, tách theo ký tự"),
            (394, "train", "Bridge (MASBridge)", "20,4 triệu tham số"),
            (496, "train", "CFM và bộ giải ODE", "20,5 triệu tham số"),
            (598, "san", "Vocos", "Phổ Mel thành sóng âm")]
    for y, l, a, b in hang:
        s.hop(0, y, 360, 54, l, a, b)
    nhan = ["câu Việt (chữ)", "câu Anh (chữ)", "h [N × 1024] và id ký tự [N]", "c [512 × T]", "Mel [100 × T]"]
    for (y, *_), n in zip(hang, nhan):
        s.noi((180, y + 54), (180, y + 100))
        s.chu(192, y + 77, n, giua=False)
    s.noi((180, 652), (180, 698))
    s.hop(0, 700, 360, 40, "san", "Audio tiếng Anh, 24 kHz")
    s.hop(400, 88, 200, 54, "san", "PhoWhisper-small encoder", "Đặc trưng âm thanh")
    s.noi((500, 142), (500, 188)); s.chu(512, 165, "H [~50/s × 768]", giua=False)
    s.hop(400, 190, 200, 54, "train", "spk_encoder", "0,33 triệu tham số")
    s.noi((500, 244), (500, 421), (362, 421))
    s.noi((500, 421), (500, 523), (362, 523))
    s.chu(512, 330, "s [192]: giọng", giua=False)


def _ben_trong(s):
    s.hop(0, 0, 285, 50, "san", "h: vector nghĩa từ NLLB", "[N × 1024]")
    s.hop(315, 0, 285, 50, "san", "id ký tự: a, b, c…, lặng", "[N]")
    for x in (142, 457):
        s.noi((x, 50), (x, 78)); s.noi((x, 130), (x, 158))
    s.hop(0, 80, 285, 50, "train", "Linear", "1024 → 512")
    s.hop(315, 80, 285, 50, "train", "Bảng embedding", "39 ký hiệu → 512")
    s.hop(0, 160, 600, 50, "train", "Cộng hai bên và vị trí, qua Transformer 4 lớp", "ra z [N × 512]")
    s.noi((142, 210), (142, 238)); s.noi((400, 210), (400, 238))
    s.hop(0, 240, 285, 50, "train", "Linear ra μ", "μ [N × 512]: âm của từng ký tự")
    s.hop(315, 240, 170, 50, "train", "DurationPredictor", "d̂ [N]: số frame")
    s.hop(520, 240, 80, 50, "san", "s: giọng", "[192]")
    s.noi((520, 265), (487, 265))
    s.noi((142, 290), (142, 318)); s.noi((400, 290), (400, 318))
    s.hop(0, 320, 485, 50, "train", "Kéo dài: lặp μ của mỗi ký tự đúng d̂ lần", "[N × 512] → [T × 512], không có tham số học")
    s.noi((242, 370), (242, 398))
    s.hop(0, 400, 485, 50, "train", "Refiner: 4 khối conv", "Làm mượt chỗ nối giữa các ký tự")
    s.noi((242, 450), (242, 478))
    s.hop(0, 480, 485, 50, "san", "c: điều kiện âm học, đầu ra của Bridge", "[512 × T]")
    s.noi((242, 530), (242, 558)); s.noi((560, 290), (560, 558))
    s.hop(140, 560, 460, 50, "train", "CFM: 8 khối conv giãn, đoán vận tốc v", "v(x_t, t, c, s) → [100 × T]")
    s.hop(0, 560, 105, 50, "san", "x0: nhiễu", "[100 × T]")
    s.noi((105, 585), (138, 585)); s.noi((370, 610), (370, 638))
    s.hop(140, 640, 460, 50, "san", "Đi theo v 32 bước (phương pháp trung điểm), ra Mel", "[100 × T], đưa sang Vocos")


def _train(s):
    s.hop(0, 0, 600, 36, "san", "Audio Anh thật (chỉ có lúc train)")
    cot = [(0, "x1: Mel thật", "Tính phổ", "[100 × T]"), (155, "c*: đáp án của c", "H, cond_proj", "[512 × T]"),
           (310, "d: thời lượng", "wav2vec2 căn", "[N]"), (465, "s: giọng", "H, spk_encoder", "[192]")]
    for x, a, b, c in cot:
        s.noi((x + 67, 36), (x + 67, 62))
        s.hop(x, 64, 135, 68, "san", a, b, c)
    for x in (67, 222, 377):
        s.noi((x, 132), (x, 158)); s.noi((x, 288), (x, 262))
    s.noi((532, 132), (532, 286))
    s.hop(0, 160, 135, 100, "loss", "L_CFM", "v với x1 − x0", "#L_prior_mel", "μ với x1")
    s.hop(155, 160, 135, 100, "loss", "L_cond", "c với c*", "#L_prior", "μ kéo dài với c*")
    s.hop(310, 160, 135, 100, "loss", "L_dur", "log d̂ với log d")
    s.hop(0, 288, 600, 50, "train", "Bridge (được học), rồi CFM (đóng băng)", "Đưa ra v, μ, c, d̂")
    s.noi((300, 366), (300, 340))
    s.hop(0, 366, 600, 50, "san", "h và id ký tự", "NLLB đọc câu Việt và câu Anh tham chiếu")


def so_do_tong_the(rong, **k): return SoDo(741, _tong_the, rong, **k)
def so_do_ben_trong(rong, **k): return SoDo(691, _ben_trong, rong, **k)
def so_do_train(rong, **k): return SoDo(417, _train, rong, **k)
