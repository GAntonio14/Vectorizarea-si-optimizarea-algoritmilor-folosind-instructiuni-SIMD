#include <iostream>
#include <immintrin.h> // Pentru instructiunile AVX
#include <malloc.h>    // Pentru _aligned_malloc si _aligned_free
#include <chrono>      // Pentru masurarea timpului de executie
#include <cmath>
#include <opencv2/opencv.hpp>
#include <string>
#include <cstring>
#include <cstdio>
#include <cstdlib>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

using namespace std;

float produs_scalar_clasic(const float* A, const float* B, int N) {
    float suma = 0.0f;
    for (int i = 0; i < N; i++) {
        suma += A[i] * B[i];
    }
    return suma;
}

float produs_scalar_avx(const float* A, const float* B, int N) {
    __m256 v_suma = _mm256_setzero_ps();
    for (int i = 0; i < N; i += 8) {
        __m256 v_A = _mm256_load_ps(&A[i]);
        __m256 v_B = _mm256_load_ps(&B[i]);
        __m256 v_produs = _mm256_mul_ps(v_A, v_B);
        v_suma = _mm256_add_ps(v_suma, v_produs);
    }
    __m128 low  = _mm256_castps256_ps128(v_suma);
    __m128 high = _mm256_extractf128_ps(v_suma, 1);
    __m128 sum4 = _mm_add_ps(low, high); // [a, b, c, d]

    // hadd = Horizontal Add
    __m128 sum2 = _mm_hadd_ps(sum4, sum4); // [a+b, c+d, a+b, c+d]
    __m128 sum1 = _mm_hadd_ps(sum2, sum2); // [a+b+c+d, ...]

    // returnam primul float din registrul sum1, care este rezultatul nostru 
    return _mm_cvtss_f32(sum1);
}

void inmultire_matrice_clasic(float* A, float* B, float* C, int latura) 
{
    for (int i = 0; i < latura; i++) 
    {           
        for (int j = 0; j < latura; j++) 
        {       
            float suma = 0.0f;
            for (int k = 0; k < latura; k++) 
            { 
                // index = rand * lungime_rand + coloana
                suma += A[i * latura + k] * B[k * latura + j];
            }
            C[i * latura + j] = suma;            
        }
    }
}

void inmultire_matrice_avx(float* A, float*B, float* C, int latura)
{
    for(int i = 0; i < latura; i++)
    {
        for(int k = 0; k < latura; k++)
        {
            float element_A = A[i * latura + k];
            // Clonam elementul din A de 8 ori
            __m256 v_A = _mm256_set1_ps(element_A);
            for(int j = 0; j < latura; j += 8)
            {
                __m256 v_B = _mm256_load_ps(&B[k * latura + j]);
                __m256 v_C = _mm256_load_ps(&C[i * latura + j]);
                __m256 v_produs = _mm256_mul_ps(v_A, v_B);
                v_C = _mm256_add_ps(v_C, v_produs);
                _mm256_store_ps(&C[i * latura + j], v_C);
            }
        }
    }
}

void crestere_luminozitate(unsigned char* imagine, int dimensiune)
{
    for(int i = 0; i < dimensiune; i++)
    {
        int valoare_noua = imagine[i] + 50;
        if(valoare_noua > 255)
        {
            valoare_noua = 255;
        }
        imagine[i] = (unsigned char)valoare_noua;
    }
}

void grayscale_clasic(unsigned char* src, unsigned char* dst, int dimensiune)
{
    for(int i = 0; i < dimensiune; i++)
    {
        int idx = i * 4;
        unsigned char r = src[idx];
        unsigned char g = src[idx + 1];
        unsigned char b = src[idx + 2];

        // formula pentru gri
        unsigned char gray = (unsigned char)(0.299f * r + 0.587f * g + 0.114f * b);

        dst[idx] = gray;
        dst[idx + 1] = gray;
        dst[idx + 2] = gray;
        dst[idx + 3] = 255;
    }
}

// In memorie, pixeli arata asa -> [R][G][B][A] (4 octeti)
// Daca citim ca int, obtinem 0xAABBGGRR

static inline __m256i grayscale_8px(__m256i pixeli)
{
    // Masca serveste la izolarea octatului de jos dintr-un int
    const __m256i mask_byte = _mm256_set1_epi32(0xFF);
    const __m256i mask_alpha = _mm256_set1_epi32((int)0XFF000000);

    const __m256 w_r = _mm256_set1_ps(0.299f);
    const __m256 w_g = _mm256_set1_ps(0.587f);
    const __m256 w_b = _mm256_set1_ps(0.114f);

    // Extragerea canalelor:
    // Exemplu concret: Avem pixeli = 0xFF804020
    // R -> 0xFF804020 & 0xFF = 0x20
    // G -> (0xFF804020 >> 8) & 0xFF = 0x40
    // B -> (0xFF804020 >> 16) & 0xFF = 0x80
    __m256i i_r = _mm256_and_si256(pixeli, mask_byte);
    __m256i i_g = _mm256_and_si256(_mm256_srli_epi32(pixeli, 8), mask_byte);
    __m256i i_b = _mm256_and_si256(_mm256_srli_epi32(pixeli, 16), mask_byte);

    // Calculul in virgula mobila:
    // _mm256_cvtepi32_ps -> converteste 8 int32 in 8 float
    __m256 f_gray = _mm256_mul_ps(_mm256_cvtepi32_ps(i_r), w_r);
    f_gray = _mm256_add_ps(f_gray, _mm256_mul_ps(_mm256_cvtepi32_ps(i_g), w_g));
    f_gray = _mm256_add_ps(f_gray, _mm256_mul_ps(_mm256_cvtepi32_ps(i_b), w_b));

    // _mm256_cvttps_epi32 -> converteste de la float la int
    __m256i i_gray = _mm256_cvttps_epi32(f_gray);

    // Reconstruirea pixelului de iesire:
    // Vrem [gri][gri][gri][255], adica 0xAAGGGGGG
    // Exemplu concret: i_gray = 0x00000040
    // out = i_gray | (i_gray << 8) = 0x004040
    // out = out | (i_gray << 16) = 0x00404040
    // out = out | 0xFF000000 = 0xFF404040
    __m256i out = _mm256_or_si256(i_gray, _mm256_slli_epi32(i_gray, 8));
    out = _mm256_or_si256(out, _mm256_slli_epi32(i_gray, 16));
    out = _mm256_or_si256(out, mask_alpha);
        
    return out;
}

void grayscale_avx(unsigned char* src, unsigned char* dst, int dimensiune)
{
    int i = 0;
    // Blocuri complete de 8 pixeli
    for (; i <= dimensiune - 8; i += 8)
    {
        __m256i pixeli = _mm256_loadu_si256((const __m256i*)(src + i * 4));
        _mm256_storeu_si256((__m256i*)(dst + i * 4), grayscale_8px(pixeli));
    }

    int pixeliRamasi = dimensiune - i;
    if (pixeliRamasi > 0)
    {
        const __m256i lane_idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        // _mm256_cmpgt_epi32 -> compara pixeliRamasi > lane_idx pe fiecare pozitie de 32 de biti.
        // Daca e adevarat, pozitia devine 0xFFFFFFFF (-1), altfel 0.
        // Exemplu concert: pentru pixeliRamasi = 3
        // lane_idx: 0  1  2  3  4  5  6  7 
        // mask:    -1 -1 -1  0  0  0  0  0 
        __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(pixeliRamasi), lane_idx);

        // _mm256_maskload_epi32 -> incarca doar pozitiile care au bitul cel mai semnificativ 1.
        // Memoria pozitiilor dezactivate (0) nu este citita deloc
        __m256i pixeli = _mm256_maskload_epi32((const int*)(src + i * 4), mask);
        // Scrie doar pozitiile active, restul ramane neatins
        _mm256_maskstore_epi32((int*)(dst + i * 4), mask, grayscale_8px(pixeli));
    }
}

void negative_clasic(unsigned char* src, unsigned char* dst, int dimensiune)
{
    for(int i = 0; i < dimensiune; i++)
    {
        int idx = i * 4;
        unsigned char r = 255 - src[idx];
        unsigned char g = 255 - src[idx + 1];
        unsigned char b = 255 - src[idx + 2];

        dst[idx] = r;
        dst[idx + 1] = g;
        dst[idx + 2] = b;
        dst[idx + 3] = 255;
    }
}

static inline __m256i negative_8px(__m256i pixeli)
{
    const __m256i mask_byte = _mm256_set1_epi32(0x00FFFFFF);
    return _mm256_xor_si256(pixeli, mask_byte);
}

void negative_avx(unsigned char* src, unsigned char* dst, int dimensiune)
{
    int i = 0;
    for (; i <= dimensiune - 8; i += 8)
    {
        __m256i pixeli = _mm256_loadu_si256((const __m256i*)(src + i * 4));
        _mm256_storeu_si256((__m256i*)(dst + i * 4), negative_8px(pixeli));
    }

    int pixeliRamasi = dimensiune - i;
    if (pixeliRamasi > 0)
    {
        const __m256i lane_idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(pixeliRamasi), lane_idx);

        __m256i pixeli = _mm256_maskload_epi32((const int*)(src + i * 4), mask);
        _mm256_maskstore_epi32((int*)(dst + i * 4), mask, negative_8px(pixeli));
    }
}

void blur_clasic(unsigned char* src, unsigned char* tmp, unsigned char* dst, int latime, int lungime)
{
    int pas_rand = latime * 4;   // cati octeti are o linie

    // Trecerea 1: orizontal, src -> tmp
    for (int y = 0; y < lungime; y++)
    {
        for (int x = 0; x < latime; x++)
        {
            int idx = (y * latime + x) * 4;
            if (x == 0 || x == latime - 1)
            {
                // marginea - copiem toti cei 4 octeti ai pixelului
                for (int c = 0; c < 4; c++)
                    tmp[idx + c] = src[idx + c];
            }
            else
            {
                for (int c = 0; c < 3; c++)   // R, G, B
                {
                    int stanga  = src[idx - 4 + c];
                    int centru  = src[idx + c];
                    int dreapta = src[idx + 4 + c];
                    tmp[idx + c] = (stanga + 2 * centru + dreapta + 2) >> 2;
                }
                tmp[idx + 3] = src[idx + 3]; // A
            }
        }
    }

    // Trecerea 2: vertical, tmp -> dst
    for (int y = 0; y < lungime; y++)
    {
        for (int x = 0; x < latime; x++)
        {
            int idx = (y * latime + x) * 4;
            if (y == 0 || y == lungime - 1)
            {
                // marginea - copiem toti cei 4 octeti ai pixelului
                for (int c = 0; c < 4; c++)
                    dst[idx + c] = tmp[idx + c];
            }
            else
            {
                for (int c = 0; c < 3; c++)   // R, G, B
                {
                    int sus  = tmp[idx - pas_rand + c];
                    int centru  = tmp[idx + c];
                    int jos = tmp[idx + pas_rand + c];
                    dst[idx + c] = (sus + 2 * centru + jos + 2) >> 2;
                }
                dst[idx + 3] = tmp[idx + 3]; // A
            }
        }
    }
}

static inline __m256i formula_121(__m256i a, __m256i b, __m256i c)
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i doi  = _mm256_set1_epi16(2);

    // Desfacem fiecare registru in doua jumatati de cate 16 valori pe 16 biti
    __m256i a_lo = _mm256_unpacklo_epi8(a, zero);
    __m256i a_hi = _mm256_unpackhi_epi8(a, zero);

    __m256i b_lo = _mm256_unpacklo_epi8(b, zero);
    __m256i b_hi = _mm256_unpackhi_epi8(b, zero);

    __m256i c_lo = _mm256_unpacklo_epi8(c, zero);
    __m256i c_hi = _mm256_unpackhi_epi8(c, zero);

    // suma_lo = a_lo + 2*b_lo + c_lo + 2
    // suma_hi la fel
    __m256i suma_lo = _mm256_add_epi16(a_lo, c_lo);
    suma_lo = _mm256_add_epi16(suma_lo, _mm256_slli_epi16(b_lo, 1));
    suma_lo = _mm256_add_epi16(suma_lo, doi);

    __m256i suma_hi = _mm256_add_epi16(a_hi, c_hi);
    suma_hi = _mm256_add_epi16(suma_hi, _mm256_slli_epi16(b_hi, 1));
    suma_hi = _mm256_add_epi16(suma_hi, doi);

    // Impartim la 4
    __m256i suma_lo_div_4 = _mm256_srli_epi16(suma_lo, 2);
    __m256i suma_hi_div_4 = _mm256_srli_epi16(suma_hi, 2);

    // Strangem inapoi pe 8 biti
    __m256i rez = _mm256_packus_epi16(suma_lo_div_4, suma_hi_div_4);
    return rez;
}

void blur_avx(unsigned char* src, unsigned char* tmp, unsigned char* dst, int latime, int lungime)
{
    int pas_rand = latime * 4;          
    int total = lungime * pas_rand;  

    // Trecerea 1: orizontal, src -> tmp. Vecinii octetului i: i - 4 si i + 4
    int i = 4;
    for (; i + 32 <= total - 4; i += 32)
    {
        __m256i a = _mm256_loadu_si256((const __m256i*)(src + i - 4)); // stanga
        __m256i b = _mm256_loadu_si256((const __m256i*)(src + i));     // centru
        __m256i c = _mm256_loadu_si256((const __m256i*)(src + i + 4)); // dreapta
        _mm256_storeu_si256((__m256i*)(tmp + i), formula_121(a, b, c));
    }
    for (; i < total - 4; i++) // coada: octetii ramasi, cu formula clasica
        tmp[i] = (src[i - 4] + 2 * src[i] + src[i + 4] + 2) >> 2;

    // Marginile
    for (int y = 0; y < lungime; y++)
    {
        int primul  = y * pas_rand;
        int ultimul = primul + pas_rand - 4;
        for (int k = 0; k < 4; k++)
        {
            tmp[primul + k]  = src[primul + k];
            tmp[ultimul + k] = src[ultimul + k];
        }
    }

    // Trecerea 2: vertical, tmp -> dst. Vecinii octetului i: i - pas_rand si i + pas_rand
    i = pas_rand;
    for (; i + 32 <= total - pas_rand; i += 32)
    {
        __m256i a = _mm256_loadu_si256((const __m256i*)(tmp + i - pas_rand)); // sus
        __m256i b = _mm256_loadu_si256((const __m256i*)(tmp + i));            // centru
        __m256i c = _mm256_loadu_si256((const __m256i*)(tmp + i + pas_rand)); // jos
        _mm256_storeu_si256((__m256i*)(dst + i), formula_121(a, b, c));
    }
    for (; i < total - pas_rand; i++)   // coada
        dst[i] = (tmp[i - pas_rand] + 2 * tmp[i] + tmp[i + pas_rand] + 2) >> 2;

    // Marginile
    for (int k = 0; k < pas_rand; k++)
    {
        dst[k] = tmp[k];
        dst[total - pas_rand + k] = tmp[total - pas_rand + k];
    }
}

bool aproape_egale(float a, float b, float tol_relativa = 1e-3f)
{
    return fabs(a - b) <= tol_relativa * fmax(fabs(a), fabs(b));
}

static void aplica_filtru(int mod, bool avx, unsigned char* src, unsigned char* tmp, unsigned char* dst, int latime, int lungime, int treceri_blur)
{
    int nr_pixeli = latime * lungime;
    switch(mod)
    {
        case 0:
            memcpy(dst, src, (size_t)nr_pixeli * 4);
            break;
        case 1:
            if(avx)
                grayscale_avx(src, dst, nr_pixeli);
            else
                grayscale_clasic(src, dst, nr_pixeli);
            break;
        case 2:
            if(avx)
                negative_avx(src, dst, nr_pixeli);
            else
                negative_clasic(src, dst, nr_pixeli);
            break;   
        default:
            // prima trecere porneste de la imaginea camerei, urmatoarele de la rezultat
            if(avx)
                blur_avx(src, tmp, dst, latime, lungime);
            else
                blur_clasic(src, tmp, dst, latime, lungime);
            for(int k = 1; k < treceri_blur; k++)
            {
                if(avx)
                    blur_avx(dst, tmp, dst, latime, lungime);
                else
                    blur_clasic(dst, tmp, dst, latime, lungime);
            }
            break;
    }
}

static void scrie_text(cv::Mat& img, const string& text, int y)
{
    // contur negru + text alb
    cv::putText(img, text, cv::Point(10, y), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
    cv::putText(img, text, cv::Point(10, y), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
}

int main(int argc, char** argv)
{
    // 0 = camera laptop-ului, 1 = camera usb
    int index_camera;
    if(argc > 1)
        index_camera = atoi(argv[1]);
    else
        index_camera = 0;

    cv::VideoCapture cam(index_camera);
    if(!cam.isOpened())
    {
        cout << "Nu se poate deschide camera " << index_camera << "\n";
        return 1;
    }

    const string FEREASTRA = "Camera - filtre AVX";
    const string SLIDER = "Potentiometru";
    cv::namedWindow(FEREASTRA);
    cv::createTrackbar(SLIDER, FEREASTRA, nullptr, 4095);

    const char* nume_mod[] = { "Normal", "Grayscale", "Negativ", "Blur" };
    bool avx = true;
    int treceri_blur = 20;
    double timp_mediu = 0.0;

    cv::Mat frame, rgba, rezultat, tmp, verificare, afisare;

    while(true)
    {
        cam >> frame;
        if(frame.empty())
        {
            cout << "Camera nu mai trimite imagini\n";
            break;
        }

        // Camera da BGR (3 octeti/pixel). Filtrele tale lucreaza pe RGBA (4 octeti/pixel, ca stb_image),
        // asa ca facem conversia direct in RGBA: grayscale ramane corect fara nicio modificare
        cv::cvtColor(frame, rgba, cv::COLOR_BGR2RGBA);
        int latime = rgba.cols;
        int lungime = rgba.rows;
        rezultat.create(rgba.size(), CV_8UC4);
        tmp.create(rgba.size(), CV_8UC4);

        int pot = cv::getTrackbarPos(SLIDER, FEREASTRA);
        int mod = (pot * 4) / 4096; // 0 ... 3

        auto t0 = chrono::high_resolution_clock::now();
        aplica_filtru(mod, avx, rgba.data, tmp.data, rezultat.data, latime, lungime, treceri_blur);
        auto t1 = chrono::high_resolution_clock::now();
        double ms = chrono::duration<double, milli>(t1 - t0).count();
        if(timp_mediu == 0.0)
            timp_mediu = ms;
        else
            timp_mediu = 0.9 * timp_mediu + 0.1 * ms; // medie glisanta

        cv::cvtColor(rezultat, afisare, cv::COLOR_RGBA2BGR);   // inapoi in BGR pentru afisare
        char linie[160];
        if (mod == 3)
            snprintf(linie, sizeof linie, "%s (%d treceri) | %s | %.2f ms", nume_mod[mod], treceri_blur, avx ? "AVX" : "clasic", timp_mediu);
        else
            snprintf(linie, sizeof linie, "%s | %s | %.2f ms", nume_mod[mod], avx ? "AVX" : "clasic", timp_mediu);
        scrie_text(afisare, linie, 25);
        snprintf(linie, sizeof linie, "pot %d | %dx%d | a: clasic/AVX  v: verifica  +/-: treceri  ESC: iesire", pot, latime, lungime);
        scrie_text(afisare, linie, 50);
        cv::imshow(FEREASTRA, afisare);

        int tasta = cv::waitKey(1);
        if (tasta == 27)
            break;
        if (tasta == 'a' || tasta == 'A')
        {
            avx = !avx;
            timp_mediu = 0.0;
        }
        if ((tasta == '+') && treceri_blur < 50)
            treceri_blur++;
        if (tasta == '-' && treceri_blur > 1)
            treceri_blur--;
        if (tasta == 'v' || tasta == 'V')
        {
            // Aplica si cealalta varianta pe acelasi frame si compara octet cu octet
            verificare.create(rgba.size(), CV_8UC4);
            aplica_filtru(mod, !avx, rgba.data, tmp.data, verificare.data, latime, lungime, treceri_blur);
            bool identice = memcmp(rezultat.data, verificare.data, (size_t)latime * lungime * 4) == 0;
            printf("%s: clasic si AVX %s\n", nume_mod[mod], identice ? "sunt identice" : "DIFERA!");
        }
        if (cv::getWindowProperty(FEREASTRA, cv::WND_PROP_VISIBLE) < 1)   // fereastra inchisa cu X
            break;
    }   
    return 0;
}