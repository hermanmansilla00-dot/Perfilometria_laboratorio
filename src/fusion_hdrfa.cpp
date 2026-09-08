// =============================================================================
//  fusion_hdrfa.cpp   (v2)
//
//  Fusion de multiples exposiciones (HDRFA, Jiang et al. 2012) para Quimera.
//
//  Este programa NO calcula fase. Su unica responsabilidad es:
//    1) Leer, para cada escalon de exposicion T_n, los N frames crudos de
//       desplazamiento de fase (ya capturados, patron proyectado fijo).
//    2) Calcular la modulacion I''_n(x,y) por escalon e invalidarla donde
//       cualquiera de los N frames sature (Ec. 10 de Jiang, generalizada
//       a N pasos).
//    3) Elegir, por pixel, el escalon ganador n*(x,y) (Ec. 11 de Jiang).
//    4) Fusionar los N frames crudos por seleccion de pixeles segun n*(x,y)
//       (Ec. 12 de Jiang): h_i(x,y) = H_i,n*(x,y)(x,y).
//
//  CAMBIOS v2:
//    - Orden de carpetas por el campo "E=<float>" del nombre, DESCENDENTE por
//      exposicion. Antes se tomaba el primer entero del nombre, que era el
//      "8" de N=8 (igual en todas), y el desempate alfabetico rompia el
//      orden de los decimales: 0.10, 11.80, 13.51, 13.72, 15.00, 2.20, ...
//    - Margen anti-empate: entre escalones cuya modulacion es estadisticamente
//      indistinguible gana el de MAYOR exposicion (mas fotones = mejor SNR),
//      en vez de decidirse por ruido. Esto elimina el moteado sal-y-pimienta.
//    - Regularizacion espacial opcional (mediana sobre n*), con revalidacion
//      de saturacion para no asignar nunca un escalon saturado a un pixel.
//    - Auto-seleccion de parametros (Jiang Sec. 2.5, Ecs. 19-21): reporta la
//      etiqueta de validez V_n y sugiere retirar los escalones inutiles.
//    - Aviso si las imagenes de entrada son JPEG (formato con perdida).
// =============================================================================

#include <opencv2/core.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <algorithm>
#include <regex>
#include <cmath>

using namespace cv;
using namespace std;
namespace fs = std::filesystem;

// =============================================================================
//  BLOQUE 0 -- Parametros de fusion
// =============================================================================
struct ParamsFusion {
    double I_sat;          // umbral de saturacion (cuentas)
    double margenRel;      // margen relativo anti-empate (ej. 0.05 = 5%)
    double modMinima;      // modulacion minima para considerar valido un pixel
    int    medianaKernel;  // 0 = sin regularizacion; 3, 5, 7 = mediana NxN
};

// =============================================================================
//  BLOQUE 1 -- Carga de imagenes y ordenamiento de carpetas por exposicion
// =============================================================================

// Extrae el valor de exposicion del nombre de carpeta buscando "E=<numero>".
// Acepta decimales ("E=13.72", "E=0.10"). Se busca especificamente la etiqueta
// E= para no confundirse con N=8 o P=160, que son iguales en todas las carpetas.
bool extraerExposicion(const string& nombre, double& E) {
    regex re("[Ee]=([0-9]+(?:\\.[0-9]+)?)");
    smatch m;
    if (regex_search(nombre, m, re)) {
        try { E = stod(m[1].str()); return true; }
        catch (...) { return false; }
    }
    return false;
}

// Orden natural por el primer entero del nombre. Se usa para los ARCHIVOS de
// franja, que si tienen un indice entero simple: captura_fase_0003.png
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

struct Escalon {
    string  ruta;
    string  nombre;
    double  E;        // exposicion en ms
    bool    tieneE;   // si se pudo parsear del nombre
};

// Lista las subcarpetas ordenadas por exposicion DESCENDENTE (mayor T primero).
// El orden importa para el criterio de desempate: el indice 0 es la mayor T.
vector<Escalon> listarEscalones(const string& parent) {
    vector<Escalon> escalones;
    for (const auto& e : fs::directory_iterator(parent)) {
        if (!fs::is_directory(e.path())) continue;
        Escalon esc;
        esc.ruta = e.path().string();
        esc.nombre = e.path().filename().string();
        esc.tieneE = extraerExposicion(esc.nombre, esc.E);
        if (!esc.tieneE) esc.E = -1.0;
        escalones.push_back(esc);
    }

    bool todosConE = !escalones.empty();
    for (const auto& esc : escalones) if (!esc.tieneE) todosConE = false;

    if (todosConE) {
        sort(escalones.begin(), escalones.end(),
            [](const Escalon& a, const Escalon& b) { return a.E > b.E; });
    }
    else {
        cout << "[WARN] No se pudo leer la etiqueta 'E=' en todas las carpetas.\n";
        cout << "       Se ordena alfabeticamente; VERIFICAR el orden reportado.\n";
        sort(escalones.begin(), escalones.end(),
            [](const Escalon& a, const Escalon& b) { return naturalSort(a.ruta, b.ruta); });
    }
    return escalones;
}

vector<Mat> loadImages(const string& folder, bool& hayJPEG) {
    vector<string> paths;
    hayJPEG = false;
    for (const auto& e : fs::directory_iterator(folder)) {
        string ext = e.path().extension().string();
        transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".png" || ext == ".bmp" || ext == ".tif"
            || ext == ".tiff" || ext == ".jpg" || ext == ".jpeg") {
            if (ext == ".jpg" || ext == ".jpeg") hayJPEG = true;
            paths.push_back(e.path().string());
        }
    }
    sort(paths.begin(), paths.end(), naturalSort);

    vector<Mat> imgs;
    Size refSize(0, 0);
    for (const auto& p : paths) {
        Mat raw = imread(p, IMREAD_GRAYSCALE);
        if (raw.empty()) { cout << "  [WARN] No se pudo leer: " << p << "\n"; continue; }
        if (imgs.empty()) refSize = raw.size();
        if (raw.size() != refSize) { cout << "  [WARN] Tamano inconsistente: " << p << "\n"; continue; }
        Mat f;
        raw.convertTo(f, CV_32F);
        imgs.push_back(f);
    }
    return imgs;
}

// =============================================================================
//  BLOQUE 2 -- Modulacion por escalon con invalidacion por saturacion
//              (Ec. 10 de Jiang, generalizada a N pasos)
// =============================================================================
//
//  I''_n(x,y) = (2/N) * sqrt( [sum_i H_i sin(2*pi*i/N)]^2
//                           + [sum_i H_i cos(2*pi*i/N)]^2 )
//                                     si H_i(x,y) < I_sat  para todo i
//             = 0                     en caso contrario
//
//  No se calcula fase aca: solo la magnitud que decide el criterio de fusion.
Mat computeModulationWithSaturation(const vector<Mat>& images, double I_sat,
    Mat& outSatMask)
{
    const int N = (int)images.size();
    const int rows = images[0].rows;
    const int cols = images[0].cols;

    vector<double> sinD(N), cosD(N);
    for (int i = 0; i < N; i++) {
        double delta = 2.0 * CV_PI * i / N;
        sinD[i] = sin(delta);
        cosD[i] = cos(delta);
    }

    Mat modulation = Mat::zeros(rows, cols, CV_32F);
    outSatMask = Mat::zeros(rows, cols, CV_8U);

    for (int r = 0; r < rows; r++) {
        float* pMod = modulation.ptr<float>(r);
        uchar* pSat = outSatMask.ptr<uchar>(r);
        for (int c = 0; c < cols; c++) {
            double s = 0.0, co = 0.0;
            bool saturado = false;
            for (int i = 0; i < N; i++) {
                double Hi = images[i].ptr<float>(r)[c];
                if (Hi >= I_sat) saturado = true;
                s += Hi * sinD[i];
                co += Hi * cosD[i];
            }
            if (saturado) { pSat[c] = 255; pMod[c] = 0.0f; }
            else { pMod[c] = (float)((2.0 / N) * sqrt(s * s + co * co)); }
        }
    }
    return modulation;
}

// =============================================================================
//  BLOQUE 3 -- Eleccion del escalon ganador con margen anti-empate
//              (Ec. 11 de Jiang + criterio de desempate por SNR)
// =============================================================================
//
//  El argmax puro de la Ec. (11) es inestable cuando dos escalones tienen
//  modulaciones separadas por menos que el ruido: la eleccion queda decidida
//  por el ruido y aparece moteado sal-y-pimienta en n*(x,y).
//
//  Criterio aplicado aca:
//    1) Se busca la modulacion maxima I''_max(x,y).
//    2) Entre TODOS los escalones con I''_n >= (1 - margen) * I''_max, se
//       elige el de MAYOR exposicion (indice mas chico, ya que la lista viene
//       ordenada descendente por T).
//  Justificacion: si dos escalones son estadisticamente indistinguibles en
//  modulacion, el de mayor exposicion acumulo mas fotones y por lo tanto tiene
//  mejor SNR; elegirlo es preferible a decidir por ruido.
//
//  Ademas se exige I''_max >= modMinima para declarar el pixel valido, lo que
//  descarta zonas sin senal util (sombras, fondo sin iluminar).
Mat computeWinnerIndex(const vector<Mat>& modulationStack,
    const ParamsFusion& par, Mat& outInvalidMask)
{
    const int Nesc = (int)modulationStack.size();
    const int rows = modulationStack[0].rows;
    const int cols = modulationStack[0].cols;

    Mat winner(rows, cols, CV_32S, Scalar(-1));
    outInvalidMask = Mat::zeros(rows, cols, CV_8U);

    for (int r = 0; r < rows; r++) {
        int* pWin = winner.ptr<int>(r);
        uchar* pInv = outInvalidMask.ptr<uchar>(r);
        for (int c = 0; c < cols; c++) {
            float best = 0.0f;
            for (int n = 0; n < Nesc; n++) {
                float v = modulationStack[n].ptr<float>(r)[c];
                if (v > best) best = v;
            }

            if (best < par.modMinima) {   // sin senal util en ningun escalon
                pWin[c] = -1;
                pInv[c] = 255;
                continue;
            }

            const float umbral = (float)((1.0 - par.margenRel) * best);
            int elegido = -1;
            for (int n = 0; n < Nesc; n++) {   // n = 0 es la mayor exposicion
                if (modulationStack[n].ptr<float>(r)[c] >= umbral) { elegido = n; break; }
            }
            pWin[c] = elegido;
            pInv[c] = (elegido == -1) ? 255 : 0;
        }
    }
    return winner;
}

// Regularizacion espacial de n*(x,y) por mediana, con revalidacion: un pixel
// nunca puede quedar asignado a un escalon en el que satura. Sin esa
// revalidacion la mediana podria introducir pixeles saturados en la fusion.
Mat regularizarWinner(const Mat& winner, const vector<Mat>& satMasks,
    const Mat& invalidMask, int kernel)
{
    if (kernel < 3) return winner.clone();

    const int Nesc = (int)satMasks.size();
    Mat win8;
    winner.convertTo(win8, CV_8U);   // indices chicos: entran en 8 bits
    Mat med;
    medianBlur(win8, med, kernel);

    Mat salida = winner.clone();
    int revertidos = 0, cambiados = 0;

    for (int r = 0; r < winner.rows; r++) {
        const int* pOrig = winner.ptr<int>(r);
        const uchar* pMed = med.ptr<uchar>(r);
        const uchar* pInv = invalidMask.ptr<uchar>(r);
        int* pOut = salida.ptr<int>(r);

        for (int c = 0; c < winner.cols; c++) {
            if (pInv[c]) continue;               // invalido: se deja invalido
            int nuevo = (int)pMed[c];
            if (nuevo == pOrig[c]) continue;
            if (nuevo < 0 || nuevo >= Nesc) continue;
            if (satMasks[nuevo].ptr<uchar>(r)[c]) { revertidos++; continue; }
            pOut[c] = nuevo;
            cambiados++;
        }
    }
    printf("[Regularizacion] mediana %dx%d: %d px reasignados, %d revertidos por saturacion\n",
        kernel, kernel, cambiados, revertidos);
    return salida;
}

// =============================================================================
//  BLOQUE 4 -- Fusion por seleccion de pixeles (Ec. 12 de Jiang)
// =============================================================================
//
//  h_i(x,y) = H_i,n*(x,y)(x,y),   i = 0..N-1
//
//  Es una seleccion, no una combinacion aritmetica: cada pixel de salida es
//  exactamente el valor crudo de UN escalon, sin modificacion. La misma
//  mascara se aplica a los N pasos, que es lo que preserva la fase (el
//  cociente que la define es invariante al factor de exposicion).
vector<Mat> fuseRawImages(const vector<vector<Mat>>& imagesByStep,
    const Mat& winnerIndex)
{
    const int Nesc = (int)imagesByStep.size();
    const int N = (int)imagesByStep[0].size();
    const int rows = winnerIndex.rows;
    const int cols = winnerIndex.cols;

    vector<Mat> fused(N);
    for (int i = 0; i < N; i++) fused[i] = Mat::zeros(rows, cols, CV_32F);

    for (int r = 0; r < rows; r++) {
        const int* pWin = winnerIndex.ptr<int>(r);
        for (int c = 0; c < cols; c++) {
            int n = pWin[c];
            if (n < 0 || n >= Nesc) continue;   // invalido: queda en 0
            for (int i = 0; i < N; i++)
                fused[i].ptr<float>(r)[c] = imagesByStep[n][i].ptr<float>(r)[c];
        }
    }
    return fused;
}

// =============================================================================
//  BLOQUE 5 -- Auto-seleccion de parametros (Jiang Sec. 2.5, Ecs. 19-21)
// =============================================================================
//
//  V_n = 1 si el escalon n gana al menos un pixel; 0 si no gana ninguno.
//  Los escalones con V_n = 0 no aportan nada y pueden retirarse de la escalera
//  en futuras adquisiciones, ahorrando tiempo de medicion.
void reportarValidez(const Mat& winnerIndex, const vector<Escalon>& escalones,
    const Mat& invalidMask)
{
    const int Nesc = (int)escalones.size();
    const int total = winnerIndex.rows * winnerIndex.cols;
    vector<int> conteo(Nesc, 0);
    int invalidos = countNonZero(invalidMask);

    for (int r = 0; r < winnerIndex.rows; r++) {
        const int* pWin = winnerIndex.ptr<int>(r);
        for (int c = 0; c < winnerIndex.cols; c++)
            if (pWin[c] >= 0 && pWin[c] < Nesc) conteo[pWin[c]]++;
    }

    printf("\n-- Estadisticas de fusion HDRFA --\n");
    printf("  %-5s %-10s %10s %9s %5s\n", "idx", "E (ms)", "pixeles", "%", "V_n");
    for (int n = 0; n < Nesc; n++)
        printf("  [%d]   %-10.2f %10d %8.1f%% %5d\n",
            n, escalones[n].E, conteo[n], 100.0 * conteo[n] / total,
            (conteo[n] > 0) ? 1 : 0);
    printf("  %-5s %-10s %10d %8.1f%%\n", "---", "invalidos", invalidos,
        100.0 * invalidos / total);

    int Nvalidos = 0;
    string lista;
    for (int n = 0; n < Nesc; n++)
        if (conteo[n] > 0) {
            Nvalidos++;
            char buf[32]; snprintf(buf, sizeof(buf), "%.2f ", escalones[n].E);
            lista += buf;
        }
    printf("\n  Escalones utiles (V_n=1): %d de %d  ->  E = %sms\n",
        Nvalidos, Nesc, lista.c_str());
    if (Nvalidos < Nesc)
        printf("  Los escalones con V_n=0 pueden retirarse de la escalera.\n");
}

// =============================================================================
//  BLOQUE 6 -- Exportacion
// =============================================================================
void guardarImagenesFusionadas(const vector<Mat>& fused, const string& outDir)
{
    fs::create_directories(outDir);
    for (size_t i = 0; i < fused.size(); i++) {
        Mat out8;
        fused[i].convertTo(out8, CV_8U);   // sin reescalar: son cuentas de camara
        char nombre[64];
        snprintf(nombre, sizeof(nombre), "captura_fase_%04zu.png", i);
        imwrite((fs::path(outDir) / nombre).string(), out8);
    }
    printf("[OK] %zu imagenes fusionadas guardadas en: %s\n", fused.size(), outDir.c_str());
}

void guardarDiagnostico(const Mat& winnerIndex, const Mat& invalidMask,
    const Mat& modulationFused, const vector<Escalon>& escalones,
    const string& outDir)
{
    fs::create_directories(outDir);
    const int Nesc = (int)escalones.size();

    // Mapa de escalon ganador con rango FIJO 0..Nesc-1 (no MINMAX), para que
    // el color de cada escalon sea comparable entre corridas distintas.
    Mat winVis(winnerIndex.size(), CV_8U, Scalar(0));
    for (int r = 0; r < winnerIndex.rows; r++) {
        const int* pW = winnerIndex.ptr<int>(r);
        uchar* pV = winVis.ptr<uchar>(r);
        for (int c = 0; c < winnerIndex.cols; c++)
            if (pW[c] >= 0) pV[c] = (uchar)(255 * pW[c] / max(Nesc - 1, 1));
    }
    Mat winColor;
    applyColorMap(winVis, winColor, COLORMAP_JET);
    winColor.setTo(Scalar(0, 0, 0), invalidMask);
    imwrite((fs::path(outDir) / "mapa_escalon_ganador.png").string(), winColor);

    imwrite((fs::path(outDir) / "mascara_invalidos.png").string(), invalidMask);

    Mat modVis;
    normalize(modulationFused, modVis, 0, 255, NORM_MINMAX, CV_8U);
    imwrite((fs::path(outDir) / "modulacion_fusionada.png").string(), modVis);

    FileStorage fsy((fs::path(outDir) / "fusion_diagnostico.yml").string(),
        FileStorage::WRITE);
    fsy << "indice_escalon_ganador" << winnerIndex;
    fsy << "mascara_invalidos" << invalidMask;
    fsy << "modulacion_fusionada" << modulationFused;
    fsy << "exposiciones_ms" << "[";
    for (const auto& e : escalones) fsy << e.E;
    fsy << "]";
    fsy.release();

    printf("[OK] Diagnostico guardado en: %s\n", outDir.c_str());
}

// =============================================================================
//  MAIN
// =============================================================================
int main() {
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_SILENT);

    cout << "=============================================================\n";
    cout << "  Fusion HDRFA v2 -- solo genera las imagenes fusionadas.\n";
    cout << "  No calcula fase. Usar la salida como carpeta de entrada\n";
    cout << "  del pipeline de calculo de fase existente.\n";
    cout << "=============================================================\n\n";

    cout << "Carpeta padre (una subcarpeta por escalon de exposicion): ";
    string carpetaPadre;
    getline(cin, carpetaPadre);

    vector<Escalon> escalones = listarEscalones(carpetaPadre);
    if (escalones.size() < 2) {
        cout << "[ERROR] Se necesitan al menos 2 escalones de exposicion.\n";
        return -1;
    }

    cout << "\nEscalones ordenados por exposicion DESCENDENTE:\n";
    for (size_t n = 0; n < escalones.size(); n++)
        printf("  [%zu] E=%6.2f ms   %s\n", n, escalones[n].E,
            escalones[n].nombre.c_str());

    ParamsFusion par;
    cout << "\nUmbral de saturacion I_sat [sugerido 250 para 8 bits]: ";
    cin >> par.I_sat;
    cout << "Margen anti-empate relativo [sugerido 0.05 = 5%]: ";
    cin >> par.margenRel;
    cout << "Modulacion minima para pixel valido [sugerido 5.0, 0 = sin filtro]: ";
    cin >> par.modMinima;
    cout << "Kernel de mediana para regularizar n* [0=sin regularizar, 3, 5]: ";
    cin >> par.medianaKernel;
    cin.ignore();

    const int Nesc = (int)escalones.size();
    vector<vector<Mat>> imagesByStep(Nesc);
    vector<Mat> modulationStack(Nesc), satMasks(Nesc);
    int N = -1;
    bool avisoJPEG = false;

    for (int n = 0; n < Nesc; n++) {
        printf("\n-- Escalon %d (E=%.2f ms) --\n", n, escalones[n].E);
        bool hayJPEG = false;
        imagesByStep[n] = loadImages(escalones[n].ruta, hayJPEG);
        if (hayJPEG) avisoJPEG = true;

        if ((int)imagesByStep[n].size() < 3) {
            cout << "[ERROR] Escalon " << n << " tiene menos de 3 imagenes.\n";
            return -1;
        }
        if (N == -1) N = (int)imagesByStep[n].size();
        else if ((int)imagesByStep[n].size() != N) {
            cout << "[ERROR] Escalon " << n << " tiene " << imagesByStep[n].size()
                << " imagenes, se esperaban " << N << ".\n";
            return -1;
        }
        printf("  %d imagenes cargadas (%dx%d)\n", N,
            imagesByStep[n][0].cols, imagesByStep[n][0].rows);

        modulationStack[n] = computeModulationWithSaturation(
            imagesByStep[n], par.I_sat, satMasks[n]);

        Mat noSat = (satMasks[n] == 0);
        Scalar mMean = mean(modulationStack[n], noSat);
        printf("  Saturados: %7d px (%5.1f%%)   I'' media (no sat): %.1f ADU\n",
            countNonZero(satMasks[n]),
            100.0 * countNonZero(satMasks[n]) / (double)(imagesByStep[n][0].total()),
            mMean[0]);
    }

    if (avisoJPEG) {
        cout << "\n[AVISO] Se detectaron imagenes JPEG. JPEG es un formato con\n";
        cout << "        perdida: introduce artefactos de bloque 8x8 que agregan\n";
        cout << "        ruido de fase. Conviene capturar en PNG o BMP.\n";
    }

    Mat invalidMask;
    Mat winnerIndex = computeWinnerIndex(modulationStack, par, invalidMask);

    if (par.medianaKernel >= 3)
        winnerIndex = regularizarWinner(winnerIndex, satMasks, invalidMask,
            par.medianaKernel);

    reportarValidez(winnerIndex, escalones, invalidMask);

    vector<Mat> fused = fuseRawImages(imagesByStep, winnerIndex);

    // Modulacion fusionada (diagnostico; no se usa para calcular fase aca).
    Mat modulationFused = Mat::zeros(winnerIndex.size(), CV_32F);
    for (int r = 0; r < winnerIndex.rows; r++) {
        const int* pWin = winnerIndex.ptr<int>(r);
        float* pMod = modulationFused.ptr<float>(r);
        for (int c = 0; c < winnerIndex.cols; c++) {
            int n = pWin[c];
            if (n >= 0) pMod[c] = modulationStack[n].ptr<float>(r)[c];
        }
    }

    cout << "\nNombre de la carpeta de salida: ";
    string nombre;
    getline(cin, nombre);
    if (nombre.empty()) nombre = "fusion_hdrfa";

    fs::path outDir = fs::path(carpetaPadre) / nombre;
    guardarImagenesFusionadas(fused, outDir.string());
    guardarDiagnostico(winnerIndex, invalidMask, modulationFused, escalones,
        (outDir / "diagnostico").string());

    cout << "\n==============================================\n";
    cout << "  Fusion completa. Para calcular la fase, usar:\n";
    cout << "  " << outDir.string() << "\n";
    cout << "==============================================\n";

    return 0;
}
