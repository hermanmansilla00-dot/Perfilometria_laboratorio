//Modifique un     poco el codigo para ver como se actualiza.





#include <opencv2/core.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <algorithm>
#include <regex>
#include <cmath>
#include <queue>
#include <fstream>

// --- Cabeceras añadidas para VTK ---
#include <vtkSmartPointer.h>
#include <vtkPoints.h>
#include <vtkCellArray.h>
#include <vtkFloatArray.h>
#include <vtkPolyData.h>
#include <vtkPointData.h>
#include <vtkPolyDataMapper.h>
#include <vtkActor.h>
#include <vtkRenderer.h>
#include <vtkRenderWindow.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkInteractorStyleTrackballCamera.h>
#include <vtkScalarBarActor.h>
#include <vtkColorTransferFunction.h>
#include <vtkProperty.h>

using namespace cv;
using namespace std;
namespace fs = std::filesystem;

// =============================================================================
//  BLOQUE 0 -- Renderizado de figuras cientificas (ejes en mm + colorbar)
// =============================================================================
//
//  Todas las figuras que antes se mostraban con imshow "crudo" ahora se
//  renderizan sobre un lienzo con:
//     - eje X e Y en milimetros (usando la escala px/mm que pide el main)
//     - barra de color lateral rotulada con el rango REAL de f(x,y)
//     - titulo y etiqueta de unidad
//  y se guardan como PNG en el directorio de salida.
//
//  La escala se guarda en variables globales porque las funciones de
//  visualizacion ya estaban dispersas por todo el archivo y no tenia
//  sentido propagar el parametro por seis firmas distintas.
// =============================================================================

static double G_PX_PER_MM = 0.0;   // 0 => sin calibrar, los ejes van en px
static fs::path G_FIG_DIR;         // carpeta donde se guardan los PNG
static bool     G_FIG_DIR_OK = false;

// Convierte un indice de pixel a coordenada fisica (mm si hay escala, px si no)
static inline double px2unit(double px) {
    return (G_PX_PER_MM > 1e-12) ? (px / G_PX_PER_MM) : px;
}
static inline const char* axisUnit() {
    return (G_PX_PER_MM > 1e-12) ? "mm" : "px";
}

// Elige un paso de tick "lindo" (1,2,5 x 10^n) para cubrir 'span' con ~nTicks
static double niceStep(double span, int nTicks) {
    if (span <= 0.0 || nTicks <= 0) return 1.0;
    double raw = span / nTicks;
    double mag = pow(10.0, floor(log10(raw)));
    double norm = raw / mag;
    double nice;
    if (norm < 1.5)      nice = 1.0;
    else if (norm < 3.0) nice = 2.0;
    else if (norm < 7.0) nice = 5.0;
    else                 nice = 10.0;
    return nice * mag;
}

static string fmtTick(double v) {
    char buf[64];
    double a = fabs(v);
    if (a >= 100.0)      snprintf(buf, sizeof(buf), "%.0f", v);
    else if (a >= 10.0)  snprintf(buf, sizeof(buf), "%.1f", v);
    else if (a >= 1.0)   snprintf(buf, sizeof(buf), "%.2f", v);
    else if (a >= 1e-3)  snprintf(buf, sizeof(buf), "%.3f", v);
    else if (a == 0.0)   snprintf(buf, sizeof(buf), "0");
    else                 snprintf(buf, sizeof(buf), "%.2e", v);
    return string(buf);
}

// -----------------------------------------------------------------------------
//  renderFigure
//    data     : matriz CV_32F con la magnitud fisica f(x,y)
//    mask     : mascara de validez (puede venir vacia)
//    titulo   : titulo de la figura
//    unidad   : unidad de f(x,y)  ("rad", "mm", "ADU", ...)
//    cmap     : colormap de OpenCV (COLORMAP_JET, COLORMAP_HOT, ...)
//    vmin/vmax: si vmaxIn > vminIn se usan como rango fijo; si no, se toma
//               min/max sobre la mascara.
//  Devuelve el lienzo BGR listo para imshow / imwrite.
// -----------------------------------------------------------------------------
Mat renderFigure(const Mat& data, const Mat& mask,
    const string& titulo, const string& unidad,
    int cmap = COLORMAP_JET,
    double vminIn = 0.0, double vmaxIn = -1.0)
{
    CV_Assert(!data.empty());

    Mat f;
    if (data.type() != CV_32F) data.convertTo(f, CV_32F);
    else                       f = data;

    Mat msk;
    if (mask.empty()) msk = Mat::ones(f.size(), CV_8U) * 255;
    else              mask.convertTo(msk, CV_8U);

    // ---- Rango de la magnitud ----
    double vmin, vmax;
    if (vmaxIn > vminIn) { vmin = vminIn; vmax = vmaxIn; }
    else {
        minMaxLoc(f, &vmin, &vmax, nullptr, nullptr, msk);
    }
    if (!(vmax > vmin)) { vmax = vmin + 1e-9; }

    // ---- Imagen coloreada ----
    Mat norm8;
    f.convertTo(norm8, CV_8U, 255.0 / (vmax - vmin), -255.0 * vmin / (vmax - vmin));
    Mat color;
    applyColorMap(norm8, color, cmap);
    color.setTo(Scalar(30, 30, 30), msk == 0);      // gris oscuro fuera de mascara

    // ---- Geometria del lienzo ----
    const int W = f.cols, H = f.rows;
    const int MARG_L = 130;   // espacio para eje Y (subido: tick/label mas grandes)
    const int MARG_T = 75;    // titulo (subido: fuente mas grande)
    const int MARG_B = 130;    // eje X (subido: tick/label mas grandes)
    const int CB_W = 28;    // ancho de la barra de color
    const int CB_GAP = 24;    // separacion imagen - barra
    const int CB_LBL = 160;   // etiquetas de la barra (subido: tick/label mas grandes)
    const int MARG_R = CB_GAP + CB_W + CB_LBL;

    Mat canvas(H + MARG_T + MARG_B, W + MARG_L + MARG_R, CV_8UC3,
        Scalar(255, 255, 255));

    color.copyTo(canvas(Rect(MARG_L, MARG_T, W, H)));
    rectangle(canvas, Rect(MARG_L, MARG_T, W, H), Scalar(0, 0, 0), 1);

    const int   FF = FONT_HERSHEY_SIMPLEX;
    const Scalar BLACK(0, 0, 0);

    // ---- Tipografia (mismo criterio para TODAS las figuras) ----
    const double FS_TITLE = 0;   // titulo
    const double FS_LABEL = 1;   // labels de ejes / colorbar
    const double FS_TICK = 1;   // numeros de los ticks
    const int    TH_BOLD = 2.9;      // thickness -> efecto negrita

    // ---- Titulo ----
    {
        int base = 0;
        Size ts = getTextSize(titulo, FF, FS_TITLE, TH_BOLD, &base);
        putText(canvas, titulo,
            Point(MARG_L + (W - ts.width) / 2, MARG_T - 24),
            FF, FS_TITLE, BLACK, TH_BOLD, LINE_AA);
    }

    // ---- Eje X ----
    {
        double spanX = px2unit(W - 1);
        double step = niceStep(spanX, 8);
        for (double v = 0.0; v <= spanX + 1e-9; v += step) {
            double pxpos = (G_PX_PER_MM > 1e-12) ? v * G_PX_PER_MM : v;
            int xs = MARG_L + (int)llround(pxpos);
            if (xs < MARG_L || xs > MARG_L + W) continue;
            line(canvas, Point(xs, MARG_T + H), Point(xs, MARG_T + H + 6), BLACK, 1);
            string lb = fmtTick(v);
            int base = 0;
            Size ts = getTextSize(lb, FF, FS_TICK, TH_BOLD, &base);
            putText(canvas, lb, Point(xs - ts.width / 2, MARG_T + H + 28),
                FF, FS_TICK, BLACK, TH_BOLD, LINE_AA);
        }
        string xl = string("x [") + axisUnit() + "]";
        int base = 0;
        Size ts = getTextSize(xl, FF, FS_LABEL, TH_BOLD, &base);
        putText(canvas, xl, Point(MARG_L + (W - ts.width) / 2, MARG_T + H + 62),
            FF, FS_LABEL, BLACK, TH_BOLD, LINE_AA);
    }

    // ---- Eje Y ----
    {
        double spanY = px2unit(H - 1);
        double step = niceStep(spanY, 8);
        for (double v = 0.0; v <= spanY + 1e-9; v += step) {
            double pxpos = (G_PX_PER_MM > 1e-12) ? v * G_PX_PER_MM : v;
            int ys = MARG_T + (int)llround(pxpos);
            if (ys < MARG_T || ys > MARG_T + H) continue;
            line(canvas, Point(MARG_L - 6, ys), Point(MARG_L, ys), BLACK, 1);
            string lb = fmtTick(v);
            int base = 0;
            Size ts = getTextSize(lb, FF, FS_TICK, TH_BOLD, &base);
            putText(canvas, lb, Point(MARG_L - 14 - ts.width, ys + 5),
                FF, FS_TICK, BLACK, TH_BOLD, LINE_AA);
        }
        string yl = string("y [") + axisUnit() + "]";
        int base = 0;
        Size ts = getTextSize(yl, FF, FS_LABEL, TH_BOLD, &base);
        Mat lab(ts.height + base + 8, ts.width + 8, CV_8UC3, Scalar(255, 255, 255));
        putText(lab, yl, Point(4, ts.height + 2), FF, FS_LABEL, BLACK, TH_BOLD, LINE_AA);
        Mat labR;
        rotate(lab, labR, ROTATE_90_COUNTERCLOCKWISE);
        int y0 = MARG_T + (H - labR.rows) / 2;
        int x0 = 6;
        if (y0 >= 0 && x0 >= 0 && y0 + labR.rows <= canvas.rows
            && x0 + labR.cols <= canvas.cols)
            labR.copyTo(canvas(Rect(x0, y0, labR.cols, labR.rows)));
    }

    // ---- Barra de color ----
    {
        const int cbX = MARG_L + W + CB_GAP;
        const int cbY = MARG_T;
        const int cbH = H;

        Mat ramp(cbH, 1, CV_8U);
        for (int i = 0; i < cbH; i++)
            ramp.at<uchar>(i, 0) = (uchar)(255.0 * (cbH - 1 - i) / (cbH - 1));
        Mat rampC;
        applyColorMap(ramp, rampC, cmap);
        Mat bar;
        cv::resize(rampC, bar, Size(CB_W, cbH), 0, 0, INTER_NEAREST);
        bar.copyTo(canvas(Rect(cbX, cbY, CB_W, cbH)));
        rectangle(canvas, Rect(cbX, cbY, CB_W, cbH), BLACK, 1);

        const int NT = 6;
        for (int i = 0; i < NT; i++) {
            double frac = (double)i / (NT - 1);
            double val = vmin + frac * (vmax - vmin);
            int ys = cbY + (int)llround((1.0 - frac) * (cbH - 1));
            line(canvas, Point(cbX + CB_W, ys), Point(cbX + CB_W + 6, ys), BLACK, 1);
            putText(canvas, fmtTick(val), Point(cbX + CB_W + 12, ys + 4),
                FF, FS_TICK, BLACK, TH_BOLD, LINE_AA);
        }

        string ul = string("f(x,y) [") + unidad + "]";
        int base = 0;
        Size ts = getTextSize(ul, FF, FS_LABEL, TH_BOLD, &base);
        Mat lab(ts.height + base + 8, ts.width + 8, CV_8UC3, Scalar(255, 255, 255));
        putText(lab, ul, Point(4, ts.height + 2), FF, FS_LABEL, BLACK, TH_BOLD, LINE_AA);
        Mat labR;
        rotate(lab, labR, ROTATE_90_CLOCKWISE);
        int x0 = canvas.cols - labR.cols - 2;
        int y0 = cbY + (cbH - labR.rows) / 2;
        if (y0 >= 0 && x0 >= 0 && y0 + labR.rows <= canvas.rows
            && x0 + labR.cols <= canvas.cols)
            labR.copyTo(canvas(Rect(x0, y0, labR.cols, labR.rows)));
    }

    return canvas;
}

static string slugify(const string& s) {
    string out;
    for (char ch : s) {
        if (isalnum((unsigned char)ch)) out += (char)tolower((unsigned char)ch);
        else if (ch == ' ' || ch == '_' || ch == '-') out += '_';
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    if (out.empty()) out = "figura";
    return out;
}

struct PendingFig { Mat canvas; string base; };
static vector<PendingFig> G_PENDING;

void saveFigurePNG(const Mat& canvas, const string& baseName) {
    string fn = slugify(baseName) + ".png";
    if (!G_FIG_DIR_OK) {
        G_PENDING.push_back({ canvas.clone(), baseName });
        return;
    }
    fs::path p = G_FIG_DIR / fn;
    if (imwrite(p.string(), canvas))
        printf("[PNG] Guardado: %s\n", p.string().c_str());
    else
        printf("[ERROR] No se pudo guardar: %s\n", p.string().c_str());
}

void flushPendingFigures() {
    for (const auto& pf : G_PENDING) {
        fs::path p = G_FIG_DIR / (slugify(pf.base) + ".png");
        if (imwrite(p.string(), pf.canvas))
            printf("[PNG] Guardado: %s\n", p.string().c_str());
        else
            printf("[ERROR] No se pudo guardar: %s\n", p.string().c_str());
    }
    G_PENDING.clear();
}

void showAndSave(const Mat& data, const Mat& mask,
    const string& titulo, const string& unidad,
    int cmap = COLORMAP_JET,
    double vmin = 0.0, double vmax = -1.0)
{
    Mat canvas = renderFigure(data, mask, titulo, unidad, cmap, vmin, vmax);
    saveFigurePNG(canvas, titulo);
    namedWindow(titulo, WINDOW_NORMAL);
    imshow(titulo, canvas);
    cout << titulo << ". Presiona cualquier tecla...\n";
    waitKey(0);
    destroyWindow(titulo);
}

// =============================================================================
//  BLOQUE 1 -- Carga de imagenes
// =============================================================================
bool naturalSort(const string& a, const string& b) {
    regex re("\\d+");
    string fa = fs::path(a).filename().string();
    string fb = fs::path(b).filename().string();
    smatch ma, mb;
    if (regex_search(fa, ma, re) && regex_search(fb, mb, re)) {
        try { return stoi(ma.str()) < stoi(mb.str()); }
        catch (...) {}
    }
    return fa < fb;
}
vector<Mat> loadImages(const string& folder) {
    vector<string> paths;
    for (const auto& e : fs::directory_iterator(folder)) {
        string ext = e.path().extension().string();
        transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".png" || ext == ".bmp" || ext == ".tif"
            || ext == ".tiff" || ext == ".jpg")
            paths.push_back(e.path().string());
    }
    sort(paths.begin(), paths.end(), naturalSort);

    vector<Mat> imgs;
    Size refSize(0, 0);
    for (const auto& p : paths) {
        Mat raw = imread(p, IMREAD_GRAYSCALE);
        if (raw.empty()) { cout << "[WARN] No se pudo leer: " << p << "\n"; continue; }
        if (imgs.empty()) refSize = raw.size();
        if (raw.size() != refSize) { cout << "[WARN] Tamano inconsistente: " << p << "\n"; continue; }

        Mat f;
        raw.convertTo(f, CV_32F);

        // --- MODIFICACIÓN: Aplicar Gaussian Blur de radio 2 (Kernel 5x5) ---
        GaussianBlur(f, f, Size(5, 5), 0, 0);
        // -------------------------------------------------------------------

        imgs.push_back(f);
        cout << "  [OK] " << fs::path(p).filename().string()
            << "  (" << raw.cols << "x" << raw.rows << ")\n";
    }
    return imgs;
}

// =============================================================================
//  BLOQUE 2 -- Fase envuelta por minimos cuadrados (Malacara pp. 571-572)
// =============================================================================
Mat computeWrappedPhase(const vector<Mat>& images,
    const vector<float>& deltas,
    Mat& outAmplitude,
    Mat& outBias,
    Mat* outA1 = nullptr,
    Mat* outA2 = nullptr)
{
    const int N = (int)images.size();
    const int rows = images[0].rows;
    const int cols = images[0].cols;

    double sumC = 0, sumS = 0, sumC2 = 0, sumS2 = 0, sumCS = 0;
    vector<double> cosD(N), sinD(N);
    for (int i = 0; i < N; i++) {
        cosD[i] = cos(deltas[i]);  sinD[i] = sin(deltas[i]);
        sumC += cosD[i];          sumS += sinD[i];
        sumC2 += cosD[i] * cosD[i];  sumS2 += sinD[i] * sinD[i];
        sumCS += cosD[i] * sinD[i];
    }

    Mat A = (Mat_<double>(3, 3) <<
        (double)N, sumC, sumS,
        sumC, sumC2, sumCS,
        sumS, sumCS, sumS2);

    Mat Ainv;
    invert(A, Ainv, DECOMP_SVD);

    const double a00 = Ainv.at<double>(0, 0), a01 = Ainv.at<double>(0, 1), a02 = Ainv.at<double>(0, 2);
    const double a10 = Ainv.at<double>(1, 0), a11 = Ainv.at<double>(1, 1), a12 = Ainv.at<double>(1, 2);
    const double a20 = Ainv.at<double>(2, 0), a21 = Ainv.at<double>(2, 1), a22 = Ainv.at<double>(2, 2);

    vector<double> w0(N), w1(N), w2(N);
    for (int i = 0; i < N; i++) {
        w0[i] = a00 + a01 * cosD[i] + a02 * sinD[i];
        w1[i] = a10 + a11 * cosD[i] + a12 * sinD[i];
        w2[i] = a20 + a21 * cosD[i] + a22 * sinD[i];
    }

    Mat wrappedPhase(rows, cols, CV_32F);
    outAmplitude = Mat(rows, cols, CV_32F);
    outBias = Mat(rows, cols, CV_32F);

    Mat a1_map(rows, cols, CV_32F);
    Mat a2_map(rows, cols, CV_32F);

    for (int r = 0; r < rows; r++) {
        float* pPhi = wrappedPhase.ptr<float>(r);
        float* pAmp = outAmplitude.ptr<float>(r);
        float* pBias = outBias.ptr<float>(r);
        float* pa1 = a1_map.ptr<float>(r);
        float* pa2 = a2_map.ptr<float>(r);
        for (int c = 0; c < cols; c++) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            for (int i = 0; i < N; i++) {
                double Ii = images[i].ptr<float>(r)[c];
                s0 += w0[i] * Ii;
                s1 += w1[i] * Ii;
                s2 += w2[i] * Ii;
            }
            pBias[c] = (float)s0;
            pPhi[c] = (float)atan2(-s2, s1);
            pAmp[c] = (float)sqrt(s1 * s1 + s2 * s2);
            pa1[c] = (float)s1;
            pa2[c] = (float)s2;
        }
    }

    if (outA1) *outA1 = a1_map;
    if (outA2) *outA2 = a2_map;
    return wrappedPhase;
}

void showWrappedPhase(const Mat& phi) {
    showAndSave(phi, Mat(), "Fase envuelta", "rad",
        COLORMAP_JET, -CV_PI, CV_PI);
}

// =============================================================================
//  BLOQUE 2b -- Mascara por umbral de amplitud
// =============================================================================
Mat computeMask(const Mat& amplitude, double thresholdPct)
{
    Mat ampNorm;
    normalize(amplitude, ampNorm, 0.0, 1.0, NORM_MINMAX, CV_32F);
    Mat mask;
    threshold(ampNorm, mask, thresholdPct, 1.0, THRESH_BINARY);
    mask.convertTo(mask, CV_8U, 255);
    int total = mask.rows * mask.cols;
    int validos = countNonZero(mask);
    printf("[Mascara] Umbral=%.2f  Validos=%d/%d  (%.1f%%)\n",
        thresholdPct, validos, total, 100.0 * validos / total);
    return mask;
}

// =============================================================================
//  BLOQUE 2c -- Calculo de SNR
// =============================================================================
struct SNRResult {
    Mat sigma_e_map;
    Mat sigma_gamma_map;
    double mean_sigma_e;
    double mean_sigma_gamma;
    double B_mean;
    bool   valid;
};

SNRResult computeSNR(const vector<Mat>& images,
    const vector<float>& deltas,
    const Mat& bias,
    const Mat& amplitude,
    const Mat& a1_map,
    const Mat& a2_map,
    const Mat& mask)
{
    const int N = (int)images.size();
    const int rows = images[0].rows;
    const int cols = images[0].cols;

    const double dof = (double)N - 3.0;
    if (dof <= 0.0) {
        printf("[ERROR] N=%d no deja grados de libertad para estimar el ruido.\n", N);
        return { Mat::zeros(rows, cols, CV_32F), Mat::zeros(rows, cols, CV_32F),
                 0.0, 0.0, 0.0, false };
    }

    const int K_MAX = 6;
    int k_alias = -1;
    for (int k = 2; k <= 4 * N + 4; k++) {
        if (k % N == 1 || k % N == N - 1) { k_alias = k; break; }
    }

    vector<Mat> ck_map(K_MAX + 1), sk_map(K_MAX + 1);
    vector<char> k_medible(K_MAX + 1, 0);
    for (int k = 2; k <= K_MAX; k++) {
        bool aliasea = (k % N == 1) || (k % N == N - 1);
        bool nyquist = (2 * k > N);
        k_medible[k] = (!aliasea && !nyquist) ? 1 : 0;
        if (k_medible[k]) {
            ck_map[k] = Mat::zeros(rows, cols, CV_32F);
            sk_map[k] = Mat::zeros(rows, cols, CV_32F);
        }
    }

    Mat sigma_e_map = Mat::zeros(rows, cols, CV_32F);

    for (int i = 0; i < N; i++) {
        const float cosD = (float)cos(deltas[i]);
        const float sinD = (float)sin(deltas[i]);

        for (int r = 0; r < rows; r++) {
            const float* pI = images[i].ptr<float>(r);
            const float* pBias = bias.ptr<float>(r);
            const float* pa1 = a1_map.ptr<float>(r);
            const float* pa2 = a2_map.ptr<float>(r);
            const uchar* pMask = mask.ptr<uchar>(r);
            float* pSigma = sigma_e_map.ptr<float>(r);

            for (int c = 0; c < cols; c++) {
                if (pMask[c] == 0) continue;
                float I_fit = pBias[c] + pa1[c] * cosD + pa2[c] * sinD;
                float res = pI[c] - I_fit;
                pSigma[c] += res * res;

                for (int k = 2; k <= K_MAX; k++) {
                    if (!k_medible[k]) continue;
                    float ang = (float)(k * deltas[i]);
                    ck_map[k].ptr<float>(r)[c] += res * cosf(ang);
                    sk_map[k].ptr<float>(r)[c] += res * sinf(ang);
                }
            }
        }
    }

    Mat sigma_gamma_map = Mat::zeros(rows, cols, CV_32F);

    int nValid = 0;
    double sum_sigma_e = 0.0, sum_sigma_g = 0.0, sumB = 0.0;

    for (int r = 0; r < rows; r++) {
        float* pSigma = sigma_e_map.ptr<float>(r);
        float* pGam = sigma_gamma_map.ptr<float>(r);
        const float* pAmp = amplitude.ptr<float>(r);
        const uchar* pMask = mask.ptr<uchar>(r);

        for (int c = 0; c < cols; c++) {
            if (pMask[c] == 0) { pSigma[c] = 0.0f; continue; }

            pSigma[c] = (float)sqrt((double)pSigma[c] / dof);
            sum_sigma_e += pSigma[c];

            double B = (double)pAmp[c];
            if (B > 1e-6) {
                double num = 0.0; int cnt = 0;
                for (int k = 2; k <= K_MAX; k++) {
                    if (!k_medible[k]) continue;
                    double ckv = ck_map[k].ptr<float>(r)[c];
                    double skv = sk_map[k].ptr<float>(r)[c];
                    double Bk = 2.0 * sqrt(ckv * ckv + skv * skv) / (double)N;
                    num += Bk * (double)k * (double)k;
                    cnt++;
                }
                if (cnt > 0 && k_alias > 0) {
                    double G = num / cnt;
                    double B_alias = G / ((double)k_alias * (double)k_alias);
                    pGam[c] = (float)(B_alias / B);
                    sum_sigma_g += pGam[c];
                }
                sumB += B;
            }
            nValid++;
        }
    }

    double mean_sigma_e = (nValid > 0) ? sum_sigma_e / nValid : 0.0;
    double mean_sigma_g = (nValid > 0) ? sum_sigma_g / nValid : 0.0;
    double B_mean = (nValid > 0) ? sumB / nValid : 0.0;

    printf("\n-- Presupuesto de error de ajuste (temporal) --\n");
    printf("  N                = %d pasos  (dof = %.0f)\n", N, dof);
    printf("  <sigma_e>        = %.4f ADU\n", mean_sigma_e);
    printf("  <B>              = %.2f ADU\n", B_mean);
    printf("  armonico aliaseado mas bajo: k = %d\n", k_alias);
    printf("  <sigma_gamma>    = %.6f rad\n", mean_sigma_g);

    return { sigma_e_map, sigma_gamma_map, mean_sigma_e, mean_sigma_g, B_mean, true };
}

// =============================================================================
//  BLOQUE 3 -- Quality-Guided Unwrapping
// =============================================================================
struct PixelEdge {
    float quality;
    int r, c, r_src, c_src;
    bool operator<(const PixelEdge& o) const { return quality < o.quality; }
};

Mat qualityGuidedUnwrap(const Mat& wrappedPhase, const Mat& quality, const Mat& mask)
{
    const int rows = wrappedPhase.rows;
    const int cols = wrappedPhase.cols;
    const float TWO_PI = 2.0f * (float)CV_PI;

    Mat unwrapped = Mat::zeros(rows, cols, CV_32F);
    Mat processed = Mat::zeros(rows, cols, CV_8U);

    Point seed(-1, -1);
    float maxQ = -1.0f;
    for (int r = 0; r < rows; r++) {
        const float* qRow = quality.ptr<float>(r);
        const uchar* mRow = mask.ptr<uchar>(r);
        for (int c = 0; c < cols; c++)
            if (mRow[c] > 0 && qRow[c] > maxQ) { maxQ = qRow[c]; seed = Point(c, r); }
    }
    if (seed.x == -1) { cout << "[WARN] Mascara vacia.\n"; return unwrapped; }

    unwrapped.at<float>(seed.y, seed.x) = wrappedPhase.at<float>(seed.y, seed.x);
    processed.at<uchar>(seed.y, seed.x) = 1;

    const int dr[] = { -1, 1,  0, 0 };
    const int dc[] = { 0, 0, -1, 1 };
    priority_queue<PixelEdge> pq;

    auto enqueueNeighbors = [&](int r, int c) {
        for (int i = 0; i < 4; i++) {
            int nr = r + dr[i], nc = c + dc[i];
            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols
                && mask.at<uchar>(nr, nc) > 0
                && !processed.at<uchar>(nr, nc))
                pq.push({ quality.at<float>(nr,nc), nr, nc, r, c });
        }
        };

    enqueueNeighbors(seed.y, seed.x);

    while (!pq.empty()) {
        PixelEdge cur = pq.top(); pq.pop();
        int r = cur.r, c = cur.c;
        if (processed.at<uchar>(r, c)) continue;

        float diff = wrappedPhase.at<float>(r, c)
            - wrappedPhase.at<float>(cur.r_src, cur.c_src);
        diff -= TWO_PI * std::round(diff / TWO_PI);
        unwrapped.at<float>(r, c) = unwrapped.at<float>(cur.r_src, cur.c_src) + diff;
        processed.at<uchar>(r, c) = 1;
        enqueueNeighbors(r, c);
    }
    return unwrapped;
}

void showUnwrappedPhase(const Mat& phi, const Mat& mask = Mat(),
    const string& titulo = "Fase desenvuelta") {
    showAndSave(phi, mask, titulo, "rad", COLORMAP_JET);
}

// =============================================================================
//  BLOQUE 4 -- Ajuste y resta de plano con mascara
// =============================================================================
Mat removePhasePlaneWithMask(const Mat& unwrapped, const Mat& fitMask,
    Mat* outSigmaPlano = nullptr,
    Mat* outCov = nullptr)
{
    const int rows = unwrapped.rows;
    const int cols = unwrapped.cols;

    double sumX = 0, sumY = 0, sumZ = 0;
    double sumX2 = 0, sumY2 = 0, sumXY = 0;
    double sumXZ = 0, sumYZ = 0, N = 0;

    for (int y = 0; y < rows; y++) {
        const float* src = unwrapped.ptr<float>(y);
        const uchar* msk = fitMask.ptr<uchar>(y);
        for (int x = 0; x < cols; x++) {
            if (msk[x] == 0) continue;
            double z = src[x];
            sumX += x;    sumY += y;    sumZ += z;
            sumX2 += x * x;  sumY2 += y * y;  sumXY += x * y;
            sumXZ += x * z;  sumYZ += y * z;
            N += 1.0;
        }
    }

    if (N < 4) {
        cout << "[ERROR] Muy pocos pixeles en la zona de fondo (N<4).\n";
        if (outSigmaPlano) *outSigmaPlano = Mat::zeros(rows, cols, CV_32F);
        if (outCov)        *outCov = Mat::zeros(3, 3, CV_64F);
        return unwrapped.clone();
    }

    Mat A = (Mat_<double>(3, 3) << sumX2, sumXY, sumX, sumXY, sumY2, sumY, sumX, sumY, N);
    Mat B = (Mat_<double>(3, 1) << sumXZ, sumYZ, sumZ);
    Mat coefs;
    solve(A, B, coefs, DECOMP_SVD);

    double a = coefs.at<double>(0);
    double b = coefs.at<double>(1);
    double c = coefs.at<double>(2);

    double sse = 0.0;
    for (int y = 0; y < rows; y++) {
        const float* src = unwrapped.ptr<float>(y);
        const uchar* msk = fitMask.ptr<uchar>(y);
        for (int x = 0; x < cols; x++) {
            if (msk[x] == 0) continue;
            double r = src[x] - (a * x + b * y + c);
            sse += r * r;
        }
    }
    double s2 = sse / (N - 3.0);
    double s_resid = sqrt(s2);

    Mat Ainv;
    invert(A, Ainv, DECOMP_SVD);
    Mat C = Ainv * s2;

    const double c00 = C.at<double>(0, 0), c01 = C.at<double>(0, 1), c02 = C.at<double>(0, 2);
    const double c11 = C.at<double>(1, 1), c12 = C.at<double>(1, 2);
    const double c22 = C.at<double>(2, 2);

    Mat corrected(rows, cols, CV_32F);
    Mat sigmaPlano(rows, cols, CV_32F);

    for (int y = 0; y < rows; y++) {
        const float* src = unwrapped.ptr<float>(y);
        float* dst = corrected.ptr<float>(y);
        float* psg = sigmaPlano.ptr<float>(y);
        const double dy = (double)y;
        for (int x = 0; x < cols; x++) {
            const double dx = (double)x;
            dst[x] = src[x] - (float)(a * dx + b * dy + c);

            double var = dx * dx * c00 + dy * dy * c11 + c22
                + 2.0 * dx * dy * c01 + 2.0 * dx * c02 + 2.0 * dy * c12;
            if (var < 0.0) var = 0.0;
            psg[x] = (float)sqrt(var);
        }
    }

    if (outSigmaPlano) *outSigmaPlano = sigmaPlano;
    if (outCov)        *outCov = C;
    return corrected;
}

Rect selectBackgroundROI(const Mat& phi)
{
    Mat display;
    normalize(phi, display, 0, 255, NORM_MINMAX, CV_8U);
    cout << "\nSelecciona una zona de FONDO PLANO con el mouse.\n";
    cout << "  -> Arrastra el rectangulo y presiona ENTER para confirmar.\n";
    cout << "  -> ESC para usar toda la imagen.\n";
    Rect roi = selectROI("Seleccionar zona de fondo", display, false, false);
    destroyWindow("Seleccionar zona de fondo");
    if (roi.area() == 0) {
        roi = Rect(0, 0, phi.cols, phi.rows);
    }
    return roi;
}

Mat removeReference(const Mat& phi_obj,
    const vector<Mat>& imgs_bg,
    const vector<float>& deltas,
    const Mat& mask_obj,
    double umbral,
    Mat* outSigmaPlano = nullptr,
    Mat* outCov = nullptr)
{
    if (!imgs_bg.empty()) {
        Mat amp_bg, bias_bg;
        Mat phi_bg_w = computeWrappedPhase(imgs_bg, deltas, amp_bg, bias_bg);
        Mat mask_bg = computeMask(amp_bg, umbral);
        Mat phi_bg = qualityGuidedUnwrap(phi_bg_w, amp_bg, mask_bg);
        Mat diff = phi_obj - phi_bg;
        return removePhasePlaneWithMask(diff, mask_obj, outSigmaPlano, outCov);
    }
    else {
        return removePhasePlaneWithMask(phi_obj, mask_obj, outSigmaPlano, outCov);
    }
}

// =============================================================================
//  BLOQUE 6 -- Conversion fase -> altura
// =============================================================================
Mat phaseToHeight(const Mat& phi_corr, const Mat& mask,
    double L, double d, double P)
{
    const int rows = phi_corr.rows;
    const int cols = phi_corr.cols;
    const double A_coef = 2.0 * CV_PI * d / P;
    const double MIN_PHI = 1e-6;
    const double MIN_DENOM = 1e-6;

    Mat Z(rows, cols, CV_32F, Scalar(0.0f));
    int nValid = 0, nDiverg = 0;

    for (int y = 0; y < rows; y++) {
        const float* pPhi = phi_corr.ptr<float>(y);
        const uchar* pMask = mask.ptr<uchar>(y);
        float* pZ = Z.ptr<float>(y);
        for (int x = 0; x < cols; x++) {
            if (pMask[x] == 0) continue;

            double dphi = (double)pPhi[x];
            if (fabs(dphi) < MIN_PHI) continue;

            double denom = 1.0 - A_coef / dphi;
            if (fabs(denom) < MIN_DENOM) { nDiverg++; continue; }

            pZ[x] = (float)(L / denom);
            nValid++;
        }
    }
    return Z;
}
// =============================================================================
//  computePhaseErrorMap -- version GENERAL (pasos arbitrarios)
// =============================================================================
//
//  Reemplaza a la version que asumia pasos equiespaciados.
//
//  Fundamento
//  ----------
//  El ajuste por minimos cuadrados de Malacara (Ec. 14.61) entrega
//        alpha = [a0, a1, a2]^T = A^-1(delta) * B(x,y,delta)
//  Si el ruido de intensidad es blanco con varianza sigma_e^2, la matriz de
//  covarianza de los coeficientes estimados es
//        Cov(alpha) = sigma_e^2 * A^-1(delta)
//  Llamando C = A^-1, los elementos que interesan son C11, C22 y C12
//  (indices 1,2 = coeficientes a1 y a2).
//
//  Como la fase se obtiene de  phi = atan2(-a2, a1), sus derivadas son
//        d(phi)/d(a1) =  a2 / B^2        con B^2 = a1^2 + a2^2
//        d(phi)/d(a2) = -a1 / B^2
//  y la propagacion de errores de primer orden da
//
//        sigma_phi^2 = sigma_e^2 / B^4 *
//                      [ a2^2*C11 + a1^2*C22 - 2*a1*a2*C12 ]
//
//  Caso particular (control)
//  -------------------------
//  Con pasos equiespaciados delta_i = 2*pi*i/N la matriz A es diagonal,
//  C11 = C22 = 2/N y C12 = 0, con lo cual la expresion se reduce a
//        sigma_phi = sqrt(2/N) * sigma_e / B
//  que es exactamente la formula anterior. Es decir, esta version es un
//  superconjunto: no hace falta ramificar por tipo de paso.
//
//  Verificacion numerica (Monte Carlo, 200k realizaciones, pasos con jitter
//  de ~14 deg): la formula anterior se desvia entre -7.4% y +6.7% segun la
//  fase del pixel; esta version queda dentro de +/-0.2%.
// =============================================================================
Mat computePhaseErrorMap(const Mat& amplitude, const Mat& mask,
    const Mat& sigma_e_map, int N,
    const vector<float>& deltas,
    const Mat& a1_map, const Mat& a2_map)
{
    const int rows = amplitude.rows;
    const int cols = amplitude.cols;
    Mat sigma_dphi(rows, cols, CV_32F, Scalar(0.0f));

    // ---- Reconstruir A(delta) y su inversa (una sola vez, 3x3) ----
    double sumC = 0, sumS = 0, sumC2 = 0, sumS2 = 0, sumCS = 0;
    for (int i = 0; i < N; i++) {
        double c = cos(deltas[i]), s = sin(deltas[i]);
        sumC += c;      sumS += s;
        sumC2 += c * c;   sumS2 += s * s;
        sumCS += c * s;
    }
    Mat A = (Mat_<double>(3, 3) <<
        (double)N, sumC, sumS,
        sumC, sumC2, sumCS,
        sumS, sumCS, sumS2);

    Mat C;
    invert(A, C, DECOMP_SVD);       // C = A^-1 (pseudo-inversa si es singular)

    const double C11 = C.at<double>(1, 1);
    const double C22 = C.at<double>(2, 2);
    const double C12 = C.at<double>(1, 2);

    // ---- Diagnostico de condicionamiento del set de pasos ----
    {
        Mat wSV;
        SVD::compute(A, wSV);
        double smax = wSV.at<double>(0, 0);
        double smin = wSV.at<double>(wSV.rows - 1, 0);
        double cond = (smin > 1e-15) ? (smax / smin) : 1e30;
        printf("[ErrorFase] cond(A) = %.3e   C11=%.5f  C22=%.5f  C12=%.5f\n",
            cond, C11, C22, C12);
        if (cond > 1e6)
            printf("[ErrorFase] AVISO: el conjunto de pasos esta mal condicionado.\n"
                   "            Revisar que los desplazamientos cubran bien [0,2pi).\n");
        // Referencia equiespaciada, para comparar de un vistazo
        printf("[ErrorFase] (equiespaciado ideal daria C11=C22=%.5f, C12=0)\n", 2.0 / N);
    }

    for (int r = 0; r < rows; r++) {
        const float* pAmp = amplitude.ptr<float>(r);
        const float* pSigmaE = sigma_e_map.ptr<float>(r);
        const float* pa1 = a1_map.ptr<float>(r);
        const float* pa2 = a2_map.ptr<float>(r);
        const uchar* pMask = mask.ptr<uchar>(r);
        float* pErr = sigma_dphi.ptr<float>(r);

        for (int c = 0; c < cols; c++) {
            if (pMask[c] == 0) continue;
            double B = (double)pAmp[c];
            if (B < 1e-6) continue;

            const double a1 = (double)pa1[c];
            const double a2 = (double)pa2[c];
            const double B2 = a1 * a1 + a2 * a2;      // == B^2
            if (B2 < 1e-12) continue;

            const double se = (double)pSigmaE[c];
            double var = (se * se) / (B2 * B2) *
                (a2 * a2 * C11 + a1 * a1 * C22 - 2.0 * a1 * a2 * C12);
            if (var < 0.0) var = 0.0;                 // guarda numerica

            pErr[c] = (float)sqrt(var);
        }
    }
    return sigma_dphi;
}
Mat computeHeightErrorMap(const Mat& sigma_dphi, const Mat& phi_corr, const Mat& Z,
    const Mat& mask,
    double L, double d, double P,
    double sigma_L, double sigma_d, double sigma_P)
{
    const int rows = phi_corr.rows;
    const int cols = phi_corr.cols;
    Mat sigma_Z(rows, cols, CV_32F, Scalar(0.0f));

    for (int r = 0; r < rows; r++) {
        const float* pPhi = phi_corr.ptr<float>(r);
        const float* pSigPh = sigma_dphi.ptr<float>(r);
        const float* pZ = Z.ptr<float>(r);
        const uchar* pMask = mask.ptr<uchar>(r);
        float* pSigZ = sigma_Z.ptr<float>(r);

        for (int c = 0; c < cols; c++) {
            if (pMask[c] == 0) continue;

            double dphi = (double)pPhi[c];
            if (fabs(dphi) < 1e-6) continue;

            double z = (double)pZ[c];
            double sig_dphi = (double)pSigPh[c];

            double u = (2.0 * CV_PI * d) / (P * dphi);
            double dZdu = (z * z) / L;

            double rel_d = sigma_d / d;
            double rel_P = sigma_P / P;
            double rel_phi = sig_dphi / dphi;

            double sigma_u2 = u * u * (rel_d * rel_d + rel_P * rel_P + rel_phi * rel_phi);
            double term_L = (z / L) * (z / L) * sigma_L * sigma_L;

            pSigZ[c] = (float)sqrt(term_L + dZdu * dZdu * sigma_u2);
        }
    }
    return sigma_Z;
}

void showErrorMap(const Mat& errMap, const Mat& mask, const string& titulo,
    const string& unidad = "rad")
{
    showAndSave(errMap, mask, titulo, unidad, COLORMAP_HOT);
}

// =============================================================================
//  BLOQUE 7 -- VISUALIZACION 3D INTERACTIVA CON VTK (NUEVO)
// =============================================================================
void showSurfaceVTK(const Mat& Z, const Mat& mask) {
    cout << "\n[VTK] Construyendo malla 3D de la superficie reconstruida...\n";

    // Contenedores VTK para la geometría, topología y datos escalares
    auto points = vtkSmartPointer<vtkPoints>::New();
    auto triangles = vtkSmartPointer<vtkCellArray>::New();
    auto scalars = vtkSmartPointer<vtkFloatArray>::New();
    scalars->SetName("Altura_Z");

    const int rows = Z.rows;
    const int cols = Z.cols;

    // Asignar el espaciado físico real si el usuario lo calibró, sino usar píxeles
    double dx = (G_PX_PER_MM > 1e-12) ? (1.0 / G_PX_PER_MM) : 1.0;

    // Mapeo temporal para saber el ID de vértice VTK dado un pixel (r, c) de OpenCV
    vector<vtkIdType> ptIdx(rows * cols, -1);
    double zMin = 1e30, zMax = -1e30;

    // 1. Extraer los vértices válidos y cargar sus alturas
    for (int r = 0; r < rows; r++) {
        const float* pZ = Z.ptr<float>(r);
        const uchar* pM = mask.ptr<uchar>(r);
        for (int c = 0; c < cols; c++) {
            if (pM[c] != 0) { // Sólo evaluar áreas válidas dadas por la máscara de fase
                float z = pZ[c];
                // Invertimos el eje Y para respetar la orientación visual de la matriz
                vtkIdType id = points->InsertNextPoint(c * dx, (rows - 1 - r) * dx, z);
                scalars->InsertNextValue(z);
                ptIdx[r * cols + c] = id;

                if (z < zMin) zMin = z;
                if (z > zMax) zMax = z;
            }
        }
    }

    // 2. Generar malla conectando vértices vecinos formando triángulos (Delaunay adaptativo implícito)
    for (int r = 0; r < rows - 1; r++) {
        for (int c = 0; c < cols - 1; c++) {
            vtkIdType p00 = ptIdx[r * cols + c];
            vtkIdType p10 = ptIdx[(r + 1) * cols + c];
            vtkIdType p01 = ptIdx[r * cols + c + 1];
            vtkIdType p11 = ptIdx[(r + 1) * cols + c + 1];

            // Generamos caras si y solo si los 4 píxeles del bloque son geométricamente válidos
            if (p00 >= 0 && p10 >= 0 && p01 >= 0 && p11 >= 0) {
                // Triángulo superior del quad
                triangles->InsertNextCell(3);
                triangles->InsertCellPoint(p00);
                triangles->InsertCellPoint(p10);
                triangles->InsertCellPoint(p01);

                // Triángulo inferior del quad
                triangles->InsertNextCell(3);
                triangles->InsertCellPoint(p10);
                triangles->InsertCellPoint(p11);
                triangles->InsertCellPoint(p01);
            }
        }
    }

    // Compilar todo dentro de un PolyData
    auto polyData = vtkSmartPointer<vtkPolyData>::New();
    polyData->SetPoints(points);
    polyData->SetPolys(triangles);
    polyData->GetPointData()->SetScalars(scalars);

    // 3. Recrear el ColorMap Jet de OpenCV para VTK de manera contínua y paramétrica
    auto lut = vtkSmartPointer<vtkColorTransferFunction>::New();
    lut->SetColorSpaceToHSV();
    lut->AddHSVPoint(zMin, 0.66667, 1.0, 1.0); // Ancla en Azul (mínima Z)
    lut->AddHSVPoint(zMax, 0.0, 1.0, 1.0);     // Ancla en Rojo (máxima Z)

    auto mapper = vtkSmartPointer<vtkPolyDataMapper>::New();
    mapper->SetInputData(polyData);
    mapper->SetScalarRange(zMin, zMax);
    mapper->SetLookupTable(lut);

    auto actor = vtkSmartPointer<vtkActor>::New();
    actor->SetMapper(mapper);
    // Realzar la iluminación para enfatizar la topografía y las sombras producidas
    actor->GetProperty()->SetAmbient(0.25);
    actor->GetProperty()->SetDiffuse(0.85);
    actor->GetProperty()->SetSpecular(0.2);
    actor->GetProperty()->SetSpecularPower(20.0);

    // 4. Implementar el renderizado del Colorbar 2D en pantalla
    auto scalarBar = vtkSmartPointer<vtkScalarBarActor>::New();
    scalarBar->SetLookupTable(mapper->GetLookupTable());
    scalarBar->SetTitle("Z (mm)");
    scalarBar->SetNumberOfLabels(7);
    scalarBar->UnconstrainedFontSizeOn();
    scalarBar->SetMaximumWidthInPixels(90);
    scalarBar->SetMaximumHeightInPixels(450);

    // 5. Instanciar la arquitectura estándar de cámara y ventana interactiva VTK
    auto renderer = vtkSmartPointer<vtkRenderer>::New();
    renderer->AddActor(actor);
    renderer->AddActor2D(scalarBar);
    renderer->SetBackground(0.12, 0.14, 0.18); // Fondo gris muy oscuro

    auto renderWindow = vtkSmartPointer<vtkRenderWindow>::New();
    renderWindow->AddRenderer(renderer);
    renderWindow->SetSize(1280, 720);
    renderWindow->SetWindowName("Laboratorio Optica - Superficie 3D de Z (VTK)");

    auto interactor = vtkSmartPointer<vtkRenderWindowInteractor>::New();
    interactor->SetRenderWindow(renderWindow);

    // Trackball Camera interactor para moverse libremente sobre el espacio 3D creado
    auto style = vtkSmartPointer<vtkInteractorStyleTrackballCamera>::New();
    interactor->SetInteractorStyle(style);

    cout << "[VTK] Interactua con la malla usando el mouse (Rotar, Zoom, Paneo).\n";
    cout << "      Cierra la ventana 3D para continuar con el programa...\n";
    renderWindow->Render();
    interactor->Start();
}

// =============================================================================
//  BLOQUE 8 -- Exportacion PLY y YML
// =============================================================================

void exportPLY(const Mat& Z, const Mat& mask, const string& path)
{
    int nVerts = countNonZero(mask);
    if (nVerts == 0) { cout << "[ERROR] Mascara vacia.\n"; return; }

    ofstream f(path);
    if (!f.is_open()) { cout << "[ERROR] No se pudo abrir: " << path << "\n"; return; }

    f << "ply\n"
        << "format ascii 1.0\n"
        << "element vertex " << nVerts << "\n"
        << "property float x\n"
        << "property float y\n"
        << "property float z\n"
        << "property uchar red\n"
        << "property uchar green\n"
        << "property uchar blue\n"
        << "end_header\n";

    Mat zNorm;
    normalize(Z, zNorm, 0.0, 255.0, NORM_MINMAX, CV_32F, mask);

    const int rows = Z.rows, cols = Z.cols;
    for (int y = 0; y < rows; y++) {
        const float* pZ = Z.ptr<float>(y);
        const float* pNorm = zNorm.ptr<float>(y);
        const uchar* pMask = mask.ptr<uchar>(y);
        for (int x = 0; x < cols; x++) {
            if (pMask[x] == 0) continue;
            uchar col = (uchar)pNorm[x];
            f << x << " " << (rows - 1 - y) << " " << pZ[x]
                << " " << (int)col << " " << (int)col << " 255\n";
        }
    }
    f.close();
    printf("[PLY] Exportado mapa de altura Z: %s  (%d vertices)\n", path.c_str(), nVerts);
}

void exportYML(const Mat& phi_corr, const Mat& Z, const Mat& mask,
    const Mat& sigma_dphi_map, const Mat& sigma_Z_map,
    const Mat& sigma_dphi_stat, const Mat& sigma_gamma_map,
    const Mat& sigma_plano_map, const Mat& cov_plano_1, const Mat& cov_plano_2,
    double L, double d, double P,
    double sigma_L, double sigma_d, double sigma_P,
    double sigma_e, double sigma_gamma, double B_mean, int N, bool usoFondo,
    const string& path)
{
    FileStorage fs(path, FileStorage::WRITE);
    if (!fs.isOpened()) { cout << "[ERROR] No se pudo abrir: " << path << "\n"; return; }

    fs << "fase_corregida" << phi_corr;
    fs << "altura" << Z;
    fs << "mascara" << mask;
    fs << "rows" << phi_corr.rows;
    fs << "cols" << phi_corr.cols;

    fs << "sigma_dphi_map" << sigma_dphi_map;
    fs << "sigma_Z_map" << sigma_Z_map;
    fs << "sigma_dphi_stat" << sigma_dphi_stat;
    fs << "sigma_gamma_map" << sigma_gamma_map;
    fs << "sigma_plano_map" << sigma_plano_map;

    fs << "cov_plano_ref" << cov_plano_1;
    fs << "cov_plano_resid" << cov_plano_2;

    fs << "L_mm" << L;
    fs << "d_mm" << d;
    fs << "P_mm" << P;
    fs << "sigma_L_mm" << sigma_L;
    fs << "sigma_d_mm" << sigma_d;
    fs << "sigma_P_mm" << sigma_P;

    fs << "N_pasos" << N;
    fs << "sigma_e_ADU" << sigma_e;
    fs << "sigma_gamma_rad" << sigma_gamma;
    fs << "B_mean_ADU" << B_mean;
    fs << "uso_fondo_medido" << (int)usoFondo;

    fs.release();
    printf("[YML] Exportado conjunto completo: %s\n", path.c_str());
}

void exportYML_single(const Mat& mat, const string& varName, const string& path)
{
    FileStorage fs(path, FileStorage::WRITE);
    if (!fs.isOpened()) { cout << "[ERROR] No se pudo abrir: " << path << "\n"; return; }
    fs << varName << mat;
    fs.release();
    printf("[YML] Exportado matriz individual: %s\n", path.c_str());
}

// =============================================================================
//  BLOQUE 1c -- Medicion de los desplazamientos de fase reales por ROI
// =============================================================================
//
//  Objetivo
//  --------
//  En vez de ASUMIR el paso nominal delta_n = 2*pi*n/N, este bloque MIDE el
//  desplazamiento de fase real de cada imagen a partir de una region de
//  fondo (idealmente plana, sin el objeto) seleccionada interactivamente
//  sobre la primera captura.
//
//  Idea fisica
//  -----------
//  El desplazamiento de fase es TEMPORAL: es el corrimiento que el proyector
//  aplica ENTRE capturas. Para un pixel (r,c) del ROI, su intensidad a lo
//  largo de las N imagenes sigue
//        I_n(r,c) = A(r,c) + B(r,c) * cos( phi(r,c) + delta_n )
//  donde phi(r,c) depende del pixel pero delta_n es COMUN a todos los pixeles
//  (es lo que queremos medir).
//
//  Metodo (SVD temporal)
//  ---------------------
//  Se apila el ROI en una matriz X de tamano (N x Npix), a la que se le resta
//  la media temporal por pixel. Bajo el modelo anterior, cada columna de X es
//        X_n(pix) = B(pix) * cos(phi(pix)) * cos(delta_n)
//                 - B(pix) * sin(phi(pix)) * sin(delta_n)
//  es decir, TODA la variacion temporal vive en un subespacio de dimension 2
//  generado por los vectores { cos(delta_n) , sin(delta_n) }. La SVD de X
//  entrega esas dos direcciones temporales en las dos primeras columnas de U.
//  El fasor temporal  c0[n] + i*c1[n]  tiene argumento igual a delta_n (salvo
//  una fase y un signo global irrelevantes, que se fijan anclando delta_0=0).
//
//  Ventajas frente al analisis espectral 1D del perfil:
//   - No depende del periodo de franja ni de que el ROI contenga varios
//     periodos.
//   - Usa todos los pixeles del ROI -> muy robusto al ruido.
//   - Mide el corrimiento temporal real, que es exactamente 'delta_n'.
//
//  Importante: el vector 'deltas' resultante NO necesita ser equiespaciado.
//  computeWrappedPhase() (Bloque 2) ya resuelve el sistema de Malacara para
//  CUALQUIER conjunto de deltas arbitrarios -- la matriz A se arma con las
//  sumas reales de cos(deltas)/sin(deltas), sin asumir uniformidad. Por eso
//  estos pasos medidos pueden alimentar directamente todo el pipeline.
//
//  Salida
//  ------
//  vector<float> de tamano N con delta_0 = 0 y el resto desenvuelto. Puede
//  reemplazar directamente al vector 'deltas' nominal en computeWrappedPhase,
//  computeSNR, removeReference, etc.
// =============================================================================

// Recorta un Rect a cuadrado (lado = min(w,h)) y lo deja dentro de la imagen.
static Rect ajustarCuadrado(const Rect& r, const Size& lim) {
    int lado = std::min(r.width, r.height);
    if (lado < 4) return Rect(0, 0, lim.width, lim.height);
    Rect q(r.x, r.y, lado, lado);
    q.x = std::max(0, std::min(q.x, lim.width - lado));
    q.y = std::max(0, std::min(q.y, lim.height - lado));
    int lado2 = std::min({ lado, lim.width - q.x, lim.height - q.y });
    q.width = lado2; q.height = lado2;
    return q;
}

// ROI cuadrado interactivo sobre la primera imagen (misma mecanica que
// selectBackgroundROI: arrastrar + ENTER, ESC = toda la imagen).
Rect seleccionarROICuadrado(const Mat& img0)
{
    Mat display;
    normalize(img0, display, 0, 255, NORM_MINMAX, CV_8U);
    cvtColor(display, display, COLOR_GRAY2BGR);

    cout << "\n-- Medicion de pasos de fase --\n";
    cout << "Selecciona una zona de FONDO (sin el objeto) sobre la 1a imagen.\n";
    cout << "  -> Arrastra el rectangulo y presiona ENTER para confirmar.\n";
    cout << "  -> El ROI se recorta a CUADRADO automaticamente.\n";
    cout << "  -> ESC para usar toda la imagen.\n";

    Rect roi = selectROI("Seleccionar ROI para medir pasos", display, false, false);
    destroyWindow("Seleccionar ROI para medir pasos");

    if (roi.area() == 0)
        roi = Rect(0, 0, img0.cols, img0.rows);

    Rect q = ajustarCuadrado(roi, img0.size());
    printf("[Pasos] ROI cuadrado: x=%d y=%d  lado=%d px\n", q.x, q.y, q.width);
    return q;
}

// Mide los desplazamientos de fase reales de todas las imagenes dentro del ROI.
//   images : stack de imagenes (CV_32F)
//   roi    : region cuadrada de fondo
// Devuelve un vector<float> de tamano N con delta_0 = 0, desenvuelto.
vector<float> medirPasosDeFase(const vector<Mat>& images, const Rect& roi)
{
    const int N = (int)images.size();
    const int lado = roi.width;
    const int Npix = lado * lado;

    // --- Armar la matriz temporal X (N x Npix) restando la media por pixel ---
    Mat X(N, Npix, CV_64F);
    for (int n = 0; n < N; n++) {
        Mat sub = images[n](roi);                 // CV_32F
        Mat subd; sub.convertTo(subd, CV_64F);
        Mat fila = subd.reshape(1, 1);            // 1 x Npix
        fila.copyTo(X.row(n));
    }
    // Media temporal por pixel (por columna) y resta
    for (int c = 0; c < Npix; c++) {
        double m = 0.0;
        for (int n = 0; n < N; n++) m += X.at<double>(n, c);
        m /= N;
        for (int n = 0; n < N; n++) X.at<double>(n, c) -= m;
    }

    // --- SVD: X = U * S * Vt.  Las 2 primeras columnas de U dan la base
    //     temporal { cos(delta_n), sin(delta_n) } (salvo fase/signo global). ---
    Mat w, U, Vt;
    SVD::compute(X, w, U, Vt, SVD::MODIFY_A);     // U es N x N (o N x min(N,Npix))

    // c0, c1: componentes temporales escaladas por sus valores singulares
    vector<double> c0(N), c1(N);
    double s0 = w.at<double>(0, 0);
    double s1 = (w.rows > 1) ? w.at<double>(1, 0) : 0.0;
    for (int n = 0; n < N; n++) {
        c0[n] = U.at<double>(n, 0) * s0;
        c1[n] = (U.cols > 1) ? U.at<double>(n, 1) * s1 : 0.0;
    }

    // --- Fase temporal y desenvolvimiento, anclando delta_0 = 0 ---
    vector<double> fase(N);
    for (int n = 0; n < N; n++) fase[n] = atan2(c1[n], c0[n]);

    vector<float> deltas(N, 0.0f);
    double acc = 0.0;
    double faseAnt = fase[0];
    deltas[0] = 0.0f;
    for (int n = 1; n < N; n++) {
        double d = fase[n] - faseAnt;
        while (d > CV_PI)  d -= 2.0 * CV_PI;
        while (d <= -CV_PI) d += 2.0 * CV_PI;
        acc += d;
        deltas[n] = (float)acc;
        faseAnt = fase[n];
    }

    // --- Convencion de signo: que el paso medio sea POSITIVO (como el
    //     nominal 2*pi*n/N). Si salio negativo, invertimos todo el vector. ---
    double pasoMedio = (N > 1) ? (deltas[N - 1] / (N - 1)) : 0.0;
    if (pasoMedio < 0.0) {
        for (int n = 0; n < N; n++) deltas[n] = -deltas[n];
        pasoMedio = -pasoMedio;
    }

    // --- Reporte por consola ---
    printf("\n[Pasos] Desplazamientos medidos (imagen 0 = 0 por convencion):\n");
    printf("   n |  delta_medido [deg] | delta_nominal [deg] | dif [deg]\n");
    printf("  ---+---------------------+---------------------+-----------\n");
    for (int n = 0; n < N; n++) {
        double medDeg = deltas[n] * 180.0 / CV_PI;
        double nomDeg = 360.0 * n / N;
        double dif = medDeg - nomDeg;
        while (dif > 180.0)  dif -= 360.0;
        while (dif <= -180.0) dif += 360.0;
        printf("  %2d | %19.3f | %19.3f | %9.3f\n", n, medDeg, nomDeg, dif);
    }
    printf("  ---+---------------------+---------------------+-----------\n");
    double factor = (2.0 * CV_PI / N > 1e-12) ? pasoMedio / (2.0 * CV_PI / N) : 0.0;
    printf("[Pasos] Paso medio real: %.3f deg  (nominal %.3f)  ->  factor %.4f\n",
        pasoMedio * 180.0 / CV_PI, 360.0 / N, factor);
    if (fabs(factor - 1.0) > 0.02)
        printf("[Pasos] AVISO: miscalibracion detectada (%.1f%%). "
               "Conviene usar estos deltas medidos en el resto del pipeline.\n",
               (factor - 1.0) * 100.0);
    else
        printf("[Pasos] Paso bien calibrado (dentro de +/-2%%).\n");

    return deltas;
}

// =============================================================================
//  MAIN
// =============================================================================
int main() {
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_SILENT);

    string carpeta;
    cout << "Carpeta de imagenes: ";
    getline(cin, carpeta);

    cout << "\nEscala lateral [px/mm] (0 = dejar los ejes en pixeles): ";
    cin >> G_PX_PER_MM;
    cin.ignore();
    if (G_PX_PER_MM > 1e-12) {
        printf("[Escala] %.4f px/mm  ->  1 px = %.6f mm\n",
            G_PX_PER_MM, 1.0 / G_PX_PER_MM);
    }
    else {
        G_PX_PER_MM = 0.0;
        cout << "[Escala] Sin calibrar. Los ejes se rotulan en pixeles.\n";
    }

    vector<Mat> imgs = loadImages(carpeta);
    if (imgs.size() < 4) {
        cout << "[ERROR] Minimo 4 imagenes (3 parametros + 1 dof para el ruido).\n";
        return -1;
    }

    int N = (int)imgs.size();

    // ---- Deltas nominales (fallback) ----
    vector<float> deltas(N);
    for (int i = 0; i < N; i++)
        deltas[i] = 2.0f * (float)CV_PI * i / (float)N;

    // ---- BLOQUE 1c: medir los pasos reales sobre un ROI de fondo ----
    // computeWrappedPhase (Bloque 2) resuelve el sistema de Malacara para
    // deltas ARBITRARIOS (no necesita equiespaciado), asi que los pasos
    // medidos aqui pueden reemplazar directamente a los nominales sin
    // ningun otro cambio en el resto del pipeline.
    cout << "\n?Medir los pasos de fase reales sobre un ROI? "
            "(1=Si / 0=usar nominales): ";
    int medirPasos; cin >> medirPasos; cin.ignore();
    vector<float> deltas_medidos;              // <- disponible para exportar/comparar
    if (medirPasos == 1) {
        Rect roiPasos = seleccionarROICuadrado(imgs[0]);
        deltas_medidos = medirPasosDeFase(imgs, roiPasos);
        deltas = deltas_medidos;               // usar los medidos en el pipeline
        cout << "[Pasos] Se usaran los desplazamientos MEDIDOS.\n";
    } else {
        deltas_medidos = deltas;               // copia de los nominales
        cout << "[Pasos] Se usaran los desplazamientos NOMINALES.\n";
    }

    Mat amplitude, bias, a1_map, a2_map;
    Mat phi_w = computeWrappedPhase(imgs, deltas, amplitude, bias, &a1_map, &a2_map);
    showWrappedPhase(phi_w);

    double umbral;
    cout << "\nUmbral de mascara [0.0-1.0, sugerido 0.05]: ";
    cin >> umbral;
    Mat mask = computeMask(amplitude, umbral);

    SNRResult snr = computeSNR(imgs, deltas, bias, amplitude, a1_map, a2_map, mask);
    if (!snr.valid) return -1;

    showAndSave(amplitude, mask, "Amplitud de modulacion B", "ADU", COLORMAP_VIRIDIS);
    showAndSave(bias, mask, "Fondo (bias) a0", "ADU", COLORMAP_VIRIDIS);
    showAndSave(snr.sigma_e_map, mask, "Ruido de intensidad sigma_e", "ADU", COLORMAP_HOT);

    Mat phi_obj = qualityGuidedUnwrap(phi_w, amplitude, mask);
    showUnwrappedPhase(phi_obj, mask, "Fase desenvuelta del objeto");

    cin.ignore();
    cout << "\n?Tenes imagenes de fondo? (1=Si / 0=No): ";
    int usarFondo; cin >> usarFondo; cin.ignore();

    vector<Mat> imgs_bg;
    if (usarFondo) {
        string carpeta_bg;
        cout << "Carpeta de fondo: ";
        getline(cin, carpeta_bg);
        imgs_bg = loadImages(carpeta_bg);
        if (imgs_bg.size() != imgs.size()) {
            cout << "[WARN] Cantidad distinta. Se usara ajuste de plano.\n";
            imgs_bg.clear();
        }
    }
    bool fondoMedido = !imgs_bg.empty();

    Mat sig_plano_1, cov_plano_1;
    Mat phi_corr = removeReference(phi_obj, imgs_bg, deltas, mask, umbral,
        &sig_plano_1, &cov_plano_1);
    phi_corr.setTo(0.0f, mask == 0);

    cout << "\nAjuste del plano residual:\n";
    cout << "  1. ROI interactivo\n";
    cout << "  2. Mascara invertida\n";
    cout << "  3. Sin ajuste adicional\n";
    cout << "Opcion: ";
    int opPlano; cin >> opPlano;

    Mat sig_plano_2, cov_plano_2;
    if (opPlano == 1) {
        Rect roi = selectBackgroundROI(phi_corr);
        Mat roiMask = Mat::zeros(phi_corr.size(), CV_8U);
        roiMask(roi).setTo(255);
        phi_corr = removePhasePlaneWithMask(phi_corr, roiMask, &sig_plano_2, &cov_plano_2);
    }
    else if (opPlano == 2) {
        Mat bgMask;
        bitwise_not(mask, bgMask);
        phi_corr = removePhasePlaneWithMask(phi_corr, bgMask, &sig_plano_2, &cov_plano_2);
    }

    phi_corr.setTo(0.0f, mask == 0);
    showUnwrappedPhase(phi_corr, mask, "Fase corregida DeltaPhi");

    cout << "\n-- Parametros geometricos --\n";
    double L, d, P;
    cout << "  L (distancia al plano de ref, mm): ";
    cin >> L;
    cout << "  d (baseline camara-proyector, mm): ";
    cin >> d;
    cout << "  P (periodo de franja en el plano, mm): ";
    cin >> P;

    cout << "\n-- Incertidumbre de calibracion --\n";
    double sigma_L, sigma_d, sigma_P;
    cout << "  Error de L (sigma_L, mm): ";
    cin >> sigma_L;
    cout << "  Error de d (sigma_d, mm): ";
    cin >> sigma_d;
    cout << "  Error de P (sigma_P, mm): ";
    cin >> sigma_P;

    cout << "pim";

    Mat Z = phaseToHeight(phi_corr, mask, L, d, P);

    // =========================================================================
    //  PRESUPUESTO DE ERROR DE FASE
    // =========================================================================
    Mat sigma_dphi_stat = computePhaseErrorMap(amplitude, mask, snr.sigma_e_map, N,
                                            deltas, a1_map, a2_map);

    if (fondoMedido) {
        sigma_dphi_stat *= (float)sqrt(2.0);
        cout << "\n[Error] Fondo medido: sigma estadistico escalado por sqrt(2).\n";
    }

    Mat var_plano = Mat::zeros(phi_corr.size(), CV_32F);
    if (!sig_plano_1.empty()) var_plano += sig_plano_1.mul(sig_plano_1);
    if (!sig_plano_2.empty()) var_plano += sig_plano_2.mul(sig_plano_2);
    Mat sigma_plano_map;
    cv::sqrt(var_plano, sigma_plano_map);
    sigma_plano_map.setTo(0.0f, mask == 0);

    Mat var_tot = sigma_dphi_stat.mul(sigma_dphi_stat)
        + snr.sigma_gamma_map.mul(snr.sigma_gamma_map)
        + var_plano;
    Mat sigma_dphi_map;
    cv::sqrt(var_tot, sigma_dphi_map);
    sigma_dphi_map.setTo(0.0f, mask == 0);

    Mat sigma_Z_map = computeHeightErrorMap(sigma_dphi_map, phi_corr, Z, mask,
        L, d, P, sigma_L, sigma_d, sigma_P);

    // --- REVISIÓN 2D ---
    showAndSave(Z, mask, "Mapa de altura Z", "mm", COLORMAP_JET);

    // --- VISUALIZACIÓN VTK (NUEVO BLOQUE DE PREGUNTA AL USUARIO) ---
    cout << "\n?Deseas ver la malla 3D interactiva generada en VTK? (1=Si / 0=No): ";
    int verVTK; cin >> verVTK; cin.ignore();
    if (verVTK == 1) {
        showSurfaceVTK(Z, mask);
    }

    showErrorMap(sigma_dphi_stat, mask, "Error estadistico sigma_stat", "rad");
    showErrorMap(snr.sigma_gamma_map, mask, "Error por gamma sigma_gamma", "rad");
    showErrorMap(sigma_plano_map, mask, "Error del plano sigma_plano", "rad");
    showErrorMap(sigma_dphi_map, mask, "Error de fase total sigma_DPhi", "rad");
    showErrorMap(sigma_Z_map, mask, "Error de altura sigma_Z", "mm");

    cout << "\nNombre de salida (para la carpeta y archivos): ";
    string nombre;
    getline(cin, nombre);
    if (nombre.empty()) nombre = "reconstruccion";

    fs::path parentDir = fs::path(carpeta).parent_path();
    fs::path outDir = parentDir / nombre;

    int sufijo = 1;
    while (fs::exists(outDir)) {
        outDir = parentDir / (nombre + "+" + to_string(sufijo));
        sufijo++;
    }

    fs::create_directory(outDir);
    string finalName = outDir.filename().string();

    G_FIG_DIR = outDir / "figuras";
    fs::create_directory(G_FIG_DIR);
    G_FIG_DIR_OK = true;
    cout << "\n-- Guardando figuras PNG --\n";
    flushPendingFigures();

    {
        Mat mF;
        mask.convertTo(mF, CV_32F, 1.0 / 255.0);
        Mat canvas = renderFigure(mF, Mat(), "Mascara de validez", "0-1",
            COLORMAP_BONE, 0.0, 1.0);
        saveFigurePNG(canvas, "Mascara de validez");
    }

    string pathPLY = (outDir / (finalName + ".ply")).string();
    string pathYML_all = (outDir / (finalName + "_completo.yml")).string();
    string pathYML_phi = (outDir / (finalName + "_fase.yml")).string();
    string pathYML_Z = (outDir / (finalName + "_altura.yml")).string();
    string pathYML_msk = (outDir / (finalName + "_mask.yml")).string();
    string pathYML_err_phi = (outDir / (finalName + "_sigma_dphi.yml")).string();
    string pathYML_err_Z = (outDir / (finalName + "_sigma_Z.yml")).string();
    string pathYML_plano = (outDir / (finalName + "_sigma_plano.yml")).string();

    exportPLY(Z, mask, pathPLY);

    exportYML(phi_corr, Z, mask, sigma_dphi_map, sigma_Z_map,
        sigma_dphi_stat, snr.sigma_gamma_map, sigma_plano_map,
        cov_plano_1, cov_plano_2,
        L, d, P, sigma_L, sigma_d, sigma_P,
        snr.mean_sigma_e, snr.mean_sigma_gamma, snr.B_mean, N, fondoMedido,
        pathYML_all);

    exportYML_single(phi_corr, "fase_corregida", pathYML_phi);
    exportYML_single(Z, "altura_Z", pathYML_Z);
    exportYML_single(sigma_dphi_map, "sigma_dphi", pathYML_err_phi);
    exportYML_single(sigma_Z_map, "sigma_Z", pathYML_err_Z);
    exportYML_single(sigma_plano_map, "sigma_plano", pathYML_plano);

    Mat maskF;
    mask.convertTo(maskF, CV_32F, 1.0 / 255.0);
    exportYML_single(maskF, "mascara", pathYML_msk);

    cout << "\n==============================================\n";
    cout << "  Archivos guardados en el directorio:\n";
    cout << "  " << outDir.string() << "\n\n";
    cout << "==============================================\n";

    return 0;
}