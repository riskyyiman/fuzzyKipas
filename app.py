from flask import Flask, render_template, request, flash
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from skfuzzy.defuzzify.exceptions import EmptyMembershipError

app = Flask(__name__)
app.secret_key = "rahasia123"  # wajib untuk flash()

# ==============
# Definisi Fuzzy
# ==============
suhu_range = np.arange(20, 41, 1)
kelembaban_range = np.arange(0, 101, 1)
kecepatan_range = np.arange(0, 186, 1)

# Membership functions
suhu_rendah = fuzz.trapmf(suhu_range, [20, 20, 25, 30])
suhu_normal = fuzz.trimf(suhu_range, [25, 30, 35])
suhu_tinggi = fuzz.trapmf(suhu_range, [30, 35, 40, 40])

kelembaban_kering = fuzz.trapmf(kelembaban_range, [0, 0, 25, 50])
kelembaban_normal = fuzz.trimf(kelembaban_range, [25, 50, 75])
kelembaban_basah = fuzz.trapmf(kelembaban_range, [50, 75, 100, 100])

kecepatan_lambat = fuzz.trapmf(kecepatan_range, [0, 0, 62, 124])
kecepatan_sedang = fuzz.trimf(kecepatan_range, [62, 124, 185])
kecepatan_cepat = fuzz.trapmf(kecepatan_range, [124, 185, 185, 185])

# Mamdani model
suhu_ctrl = ctrl.Antecedent(suhu_range, 'suhu')
kelembaban_ctrl = ctrl.Antecedent(kelembaban_range, 'kelembaban')
kecepatan_ctrl = ctrl.Consequent(kecepatan_range, 'kecepatan')

suhu_ctrl['dingin'] = suhu_rendah
suhu_ctrl['hangat'] = suhu_normal
suhu_ctrl['panas'] = suhu_tinggi

kelembaban_ctrl['kering'] = kelembaban_kering
kelembaban_ctrl['normal'] = kelembaban_normal
kelembaban_ctrl['basah'] = kelembaban_basah

kecepatan_ctrl['lambat'] = kecepatan_lambat
kecepatan_ctrl['sedang'] = kecepatan_sedang
kecepatan_ctrl['cepat'] = kecepatan_cepat

rules = [
    ctrl.Rule(suhu_ctrl['dingin'] & kelembaban_ctrl['kering'], kecepatan_ctrl['lambat']),
    ctrl.Rule(suhu_ctrl['dingin'] & kelembaban_ctrl['normal'], kecepatan_ctrl['lambat']),
    ctrl.Rule(suhu_ctrl['dingin'] & kelembaban_ctrl['basah'], kecepatan_ctrl['lambat']),
    ctrl.Rule(suhu_ctrl['hangat'] & kelembaban_ctrl['kering'], kecepatan_ctrl['sedang']),
    ctrl.Rule(suhu_ctrl['hangat'] & kelembaban_ctrl['normal'], kecepatan_ctrl['sedang']),
    ctrl.Rule(suhu_ctrl['hangat'] & kelembaban_ctrl['basah'], kecepatan_ctrl['cepat']),
    ctrl.Rule(suhu_ctrl['panas'] & kelembaban_ctrl['kering'], kecepatan_ctrl['sedang']),
    ctrl.Rule(suhu_ctrl['panas'] & kelembaban_ctrl['normal'], kecepatan_ctrl['cepat']),
    ctrl.Rule(suhu_ctrl['panas'] & kelembaban_ctrl['basah'], kecepatan_ctrl['cepat']),
]

pengendali_kipas = ctrl.ControlSystem(rules)
simulasi_mamdani = ctrl.ControlSystemSimulation(pengendali_kipas)

# ==============
# Flask Route
# ==============
@app.route("/", methods=["GET", "POST"])
def index():
    mamdani = None
    tsukamoto = None

    if request.method == "POST":
        try:
            suhu_in = float(request.form["suhu"])
            kelembaban_in = float(request.form["kelembaban"])

            # ---- Mamdani ----
            simulasi_mamdani.input['suhu'] = suhu_in
            simulasi_mamdani.input['kelembaban'] = kelembaban_in
            simulasi_mamdani.compute()
            mamdani = round(simulasi_mamdani.output['kecepatan'], 2)

            # ---- Tsukamoto (manual) ----
            s_r = fuzz.interp_membership(suhu_range, suhu_rendah, suhu_in)
            s_n = fuzz.interp_membership(suhu_range, suhu_normal, suhu_in)
            s_t = fuzz.interp_membership(suhu_range, suhu_tinggi, suhu_in)

            k_k = fuzz.interp_membership(kelembaban_range, kelembaban_kering, kelembaban_in)
            k_n = fuzz.interp_membership(kelembaban_range, kelembaban_normal, kelembaban_in)
            k_b = fuzz.interp_membership(kelembaban_range, kelembaban_basah, kelembaban_in)

            rule1 = np.fmin(s_r, k_k); out1 = np.fmin(rule1, kecepatan_lambat)
            rule2 = np.fmin(s_r, k_n); out2 = np.fmin(rule2, kecepatan_lambat)
            rule3 = np.fmin(s_r, k_b); out3 = np.fmin(rule3, kecepatan_lambat)
            rule4 = np.fmin(s_n, k_k); out4 = np.fmin(rule4, kecepatan_sedang)
            rule5 = np.fmin(s_n, k_n); out5 = np.fmin(rule5, kecepatan_sedang)
            rule6 = np.fmin(s_n, k_b); out6 = np.fmin(rule6, kecepatan_cepat)
            rule7 = np.fmin(s_t, k_k); out7 = np.fmin(rule7, kecepatan_sedang)
            rule8 = np.fmin(s_t, k_n); out8 = np.fmin(rule8, kecepatan_cepat)
            rule9 = np.fmin(s_t, k_b); out9 = np.fmin(rule9, kecepatan_cepat)

            aggregated = np.fmax(out1, np.fmax(out2, np.fmax(out3, np.fmax(out4, np.fmax(out5,
                        np.fmax(out6, np.fmax(out7, np.fmax(out8, out9))))))))
            tsukamoto = round(fuzz.defuzz(kecepatan_range, aggregated, 'centroid'), 2)

        except EmptyMembershipError:
            flash("⚠️ Input tidak valid! Angka di luar jangkauan fuzzy.", "error")
        except Exception as e:
            flash(f"⚠️ Terjadi kesalahan: {e}", "error")

    return render_template("index.html", mamdani=mamdani, tsukamoto=tsukamoto)

if __name__ == "__main__":
    app.run(debug=True)
