#include <iostream>
#include <immintrin.h> // Pentru instructiunile AVX
#include <malloc.h>    // Pentru _aligned_malloc si _aligned_free
#include <chrono>      // Pentru masurarea timpului de executie
#include <cmath>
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

// Singura diferenta, loadu in loc de load
float produs_scalar_avx_nealiniat(const float* A, const float* B, int N)
{
    __m256 v_suma = _mm256_setzero_ps();
    for(int i = 0; i < N; i += 8)
    {
        __m256 v_A = _mm256_loadu_ps(&A[i]);
        __m256 v_B = _mm256_loadu_ps(&B[i]);
        __m256 v_produs = _mm256_mul_ps(v_A, v_B);
        v_suma = _mm256_add_ps(v_suma, v_produs);
    }
    __m128 low  = _mm256_castps256_ps128(v_suma);
    __m128 high = _mm256_extractf128_ps(v_suma, 1);
    __m128 sum4 = _mm_add_ps(low, high);

    __m128 sum2 = _mm_hadd_ps(sum4, sum4); 
    __m128 sum1 = _mm_hadd_ps(sum2, sum2);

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

int main(int argc, char** argv)
{
    const int LATURA_MATRICE = 1024; 
    const int DIM_TOTALA = LATURA_MATRICE * LATURA_MATRICE;

    float* A = (float*)_aligned_malloc(DIM_TOTALA * sizeof(float), 32);
    float* B = (float*)_aligned_malloc(DIM_TOTALA * sizeof(float), 32);
    float* C = (float*)_aligned_malloc(DIM_TOTALA * sizeof(float), 32);

    float* A_rand = (float*)_aligned_malloc(DIM_TOTALA * sizeof(float), 32);
    float* B_rand = (float*)_aligned_malloc(DIM_TOTALA * sizeof(float), 32);
    float* C_rand = (float*)_aligned_malloc(DIM_TOTALA * sizeof(float), 32);

    float* C_avx = (float*)_aligned_malloc(DIM_TOTALA * sizeof(float), 32);
    float* C_avx_rand = (float*)_aligned_malloc(DIM_TOTALA * sizeof(float), 32);

    float A_test[2] = {2.0f, 5.0f};
    float B_test[2] = {3.0f, 4.0f};

    float A_mat_test[9] = {1.0f, 2.0f, 3.0f,
                         4.0f, 5.0f, 6.0f,
                         7.0f, 8.0f, 9.0f};
    float B_mat_test[9] = {9.0f, 8.0f, 7.0f,
                         6.0f, 5.0f, 4.0f,
                         3.0f, 2.0f, 1.0f};
    float C_mat_test[9] = {};

    if(A == nullptr || B == nullptr || C == nullptr
    || A_rand == nullptr || B_rand == nullptr || C_rand == nullptr
    || C_avx == nullptr || C_avx_rand == nullptr) 
    {
        cout << "Eroare la alocare!\n"; 
        return 1;
    }

    for(int i = 0; i < DIM_TOTALA; i++) 
    {
        A[i] = 1.0f; 
        B[i] = 2.0f; 
        C[i] = 0.0f;
        A_rand[i] = rand() % 100;
        B_rand[i] = rand() % 100;
        C_rand[i] = 0.0f;
        C_avx[i] = 0.0f;
        C_avx_rand[i] = 0.0f;
    }

    float* buf_A      = (float*)_aligned_malloc((DIM_TOTALA + 1) * sizeof(float), 32);
    float* buf_B      = (float*)_aligned_malloc((DIM_TOTALA + 1) * sizeof(float), 32);
    float* buf_A_rand = (float*)_aligned_malloc((DIM_TOTALA + 1) * sizeof(float), 32);
    float* buf_B_rand = (float*)_aligned_malloc((DIM_TOTALA + 1) * sizeof(float), 32);
    float* A_neal      = buf_A + 1;
    float* B_neal      = buf_B + 1;
    float* A_rand_neal = buf_A_rand + 1;
    float* B_rand_neal = buf_B_rand + 1;
    memcpy(A_neal, A, DIM_TOTALA * sizeof(float));
    memcpy(B_neal, B, DIM_TOTALA * sizeof(float));
    memcpy(A_rand_neal, A_rand, DIM_TOTALA * sizeof(float));
    memcpy(B_rand_neal, B_rand, DIM_TOTALA * sizeof(float));

    // PRODUS SCALAR
    cout << "--- TEST 1: Produs Scalar ---" << endl;
    cout << "\nSe calculeaza produsul scalar:\n->Test corectitudine:\n";
    float rez_test = produs_scalar_clasic(A_test, B_test, 2);
    cout << "\t-> Rezultat test simplu (A_test * B_test): " << rez_test <<"\n";
    
    // VALORI IMPLICITE
    auto start_ps = chrono::high_resolution_clock::now();
    float rez_scalar = produs_scalar_clasic(A, B, DIM_TOTALA);
    auto end_ps = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> timp_ps_scalar = end_ps - start_ps;

    auto start_avx = chrono::high_resolution_clock::now();
    float rez_avx = produs_scalar_avx(A, B, DIM_TOTALA);
    auto end_avx = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> timp_ps_avx = end_avx - start_avx;

    auto start_avx_nealiniat = chrono::high_resolution_clock::now();
    float rez_avx_nealiniat = produs_scalar_avx_nealiniat(A_neal, B_neal, DIM_TOTALA);
    auto end_avx_nealiniat = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> timp_ps_avx_nealiniat = end_avx_nealiniat - start_avx_nealiniat;

    // VALORI RANDOM
    auto start_ps_rand = chrono::high_resolution_clock::now();
    float rez_scalar_rand = produs_scalar_clasic(A_rand, B_rand, DIM_TOTALA);
    auto end_ps_rand = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> timp_ps_scalar_rand = end_ps_rand - start_ps_rand;

    auto start_avx_rand = chrono::high_resolution_clock::now();
    float rez_avx_rand = produs_scalar_avx(A_rand, B_rand, DIM_TOTALA);
    auto end_avx_rand = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> timp_ps_avx_rand = end_avx_rand - start_avx_rand;

    auto start_avx_rand_nealiniat = chrono::high_resolution_clock::now();
    float rez_avx_rand_nealiniat = produs_scalar_avx_nealiniat(A_rand_neal, B_rand_neal, DIM_TOTALA);
    auto end_avx_rand_nealiniat = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> timp_ps_avx_rand_nealiniat = end_avx_rand_nealiniat - start_avx_rand_nealiniat;

    cout << "\t-> Rezultat test mare (Clasic): " << rez_scalar << "\n";
    cout << "\t-> Rezultat test mare (AVX):    " << rez_avx << "\n";
    cout << "\t-> Rezultat test mare (AVX nealiniat):    " << rez_avx_nealiniat << "\n";
    cout << "\t-> Rezultat test mare RANDOM (Clasic): " << rez_scalar_rand << "\n";
    cout << "\t-> Rezultat test mare RANDOM (AVX):    " << rez_avx_rand << "\n";
    cout << "\t-> Rezultat test mare RANDOM (AVX nealiniat):    " << rez_avx_rand_nealiniat << "\n";
    if(!aproape_egale(rez_scalar, rez_avx) || !aproape_egale(rez_scalar_rand, rez_avx_rand)
    || rez_avx != rez_avx_nealiniat || rez_avx_rand != rez_avx_rand_nealiniat)
        cout << "\t-> Status: !!!ATENTIE!!! Rezultatele nu coincid!\n";
    else
        cout << "\t-> Status: Succes!\n";
    cout << "-> Terminat! Timp Scalar: " << timp_ps_scalar.count() << " ms | Timp AVX: " << timp_ps_avx.count() << " ms | Timp AVX nealiniat: " << timp_ps_avx_nealiniat.count() << " ms\n";
    cout << "-> Terminat! Timp Scalar valori RANDOM: " << timp_ps_scalar_rand.count() << " ms | Timp AVX: " << timp_ps_avx_rand.count() << " ms | Timp AVX nealiniat: " << timp_ps_avx_rand_nealiniat.count() << " ms\n";
    cout << "-> SPEEDUP: " << timp_ps_scalar.count() / timp_ps_avx.count() << " x\n\n";
    cout << "-> SPEEDUP valori RANDOM: " << timp_ps_scalar_rand.count() / timp_ps_avx_rand.count() << " x\n\n";

    // INMULTIRE MATRICI
    cout << "--- TEST 2: Inmultire Matrice ---" << endl;
    cout << "-> Test corectitudine:" <<  endl;
    inmultire_matrice_clasic(A_mat_test, B_mat_test, C_mat_test, 3);

    for (int i = 0; i < 3; i++) 
    {
        cout << "\t";
        for (int j = 0; j < 3; j++) 
        {
            cout << C_mat_test[i * 3 + j] << "\t";
        }
        cout << "\n";
    }

    cout << "Se calculeaza inmultirea matricelor (" << LATURA_MATRICE << "x" << LATURA_MATRICE << ")" << endl;
    
    // VALORI IMPLICITE
    auto start_mat = chrono::high_resolution_clock::now();
    inmultire_matrice_clasic(A, B, C, LATURA_MATRICE);
    auto end_mat = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> timp_mat_scalar = end_mat - start_mat;

    auto start_mat_avx = chrono::high_resolution_clock::now();
    inmultire_matrice_avx(A, B, C_avx, LATURA_MATRICE);
    auto end_mat_avx = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> timp_mat_avx = end_mat_avx - start_mat_avx;

    // VALORI RANDOM
    auto start_mat_rand = chrono::high_resolution_clock::now();
    inmultire_matrice_clasic(A_rand, B_rand, C_rand, LATURA_MATRICE);
    auto end_mat_rand = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> timp_mat_scalar_rand = end_mat_rand - start_mat_rand;

    auto start_mat_avx_rand = chrono::high_resolution_clock::now();
    inmultire_matrice_avx(A_rand, B_rand, C_avx_rand, LATURA_MATRICE);
    auto end_mat_avx_rand = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> timp_mat_avx_rand = end_mat_avx_rand - start_mat_avx_rand;

    bool identice = true;
    for(int i = 0; i < DIM_TOTALA; i++)
    {
        if((C[i] - C_avx[i] != 0) || (C_rand[i] - C_avx_rand[i] != 0))
        {
            identice = false;
            break;
        }
    }

    cout << "\t-> Rezultat test mare (clasic): ";
    for(int i = 0; i < 10; i++)
    {
        cout << C[i] << " | ";
    }
    cout << "...";
    cout << " | " << C[DIM_TOTALA - 2] << " | " << C[DIM_TOTALA - 1] << "\n"; 
    cout << "\t-> Rezultat test mare (AVX):    ";
    for(int i = 0; i < 10; i++)
    {
        cout << C_avx[i] << " | ";
    }
    cout << "...";
    cout << " | " << C_avx[DIM_TOTALA - 2] << " | " << C_avx[DIM_TOTALA - 1] << "\n"; 

    cout << "\t-> Rezultat test mare RANDOM (clasic): ";
    for(int i = 0; i < 10; i++)
    {
        cout << C_rand[i] << " | ";
    }
    cout << "...";
    cout << " | " << C_rand[DIM_TOTALA - 2] << " | " << C_rand[DIM_TOTALA - 1] << "\n"; 
    cout << "\t-> Rezultat test mare RANDOM (AVX):    ";
    for(int i = 0; i < 10; i++)
    {
        cout << C_avx_rand[i] << " | ";
    }
    cout << "...";
    cout << " | " << C_avx_rand[DIM_TOTALA - 2] << " | " << C_avx_rand[DIM_TOTALA - 1] << "\n"; 

    if(identice)
        cout << "\t-> Status: Succes!\n";
    else
        cout << "\tStatus: REZULTATE DIFERITE!\n";
    cout << "\t-> Terminat! Timp Scalar: " << timp_mat_scalar.count() << " ms | Timp AVX : " << timp_mat_avx.count() << " ms\n";
    cout << "\t-> Terminat! Timp Scalar valori RANDOM: " << timp_mat_scalar_rand.count() << " ms | Timp AVX : " << timp_mat_avx_rand.count() << " ms\n";
    cout << "\t-> SPEEDUP: " << timp_mat_scalar.count() / timp_mat_avx.count() << " x\n";
    cout << "\t-> SPEEDUP valori RANDOM: " << timp_mat_scalar_rand.count() / timp_mat_avx_rand.count() << " x\n\n";

    // PROCESAREA PIXELILOR
    cout << "--- TEST 3: Procesarea pixelilor ---" << endl;
    int latime, lungime, canale;
    unsigned char* imagine = stbi_load("cluj.jpg", &latime, &lungime, &canale, 0);
    if(imagine == nullptr)
    {
        cout << "Eroare la incarcarea imaginii!" << endl;
        return 2;
    }
    int dimensiune = latime * lungime * canale;

    auto start_img = chrono::high_resolution_clock::now();
    crestere_luminozitate(imagine, dimensiune);
    auto end_img = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> timp_img = end_img - start_img;

    cout << "\t-> Terminat! Timp executie : " << timp_img.count() << " ms\n\n";
    stbi_write_jpg("cluj+.jpg", latime, lungime, canale, imagine, 100);
    stbi_image_free(imagine);

    // GRAYSCALE
    cout << "--- TEST 4: Grayscale ---" << endl;
    unsigned char* img_orig = stbi_load("cluj.jpg", &latime, &lungime, &canale, 4);
    if (img_orig == nullptr) 
    {
        cout << "Eroare la incarcarea imaginii!" << endl;
        return 2;
    }

    int nr_pixeli = latime * lungime;
    //cout << "\nNR PIXELI POPA ELENA LUMINITA: "<< nr_pixeli << endl;
    unsigned char* img_gray_clasic = new unsigned char[nr_pixeli * 4];
    unsigned char* img_gray_avx    = new unsigned char[nr_pixeli * 4];

    auto start_gc = chrono::high_resolution_clock::now();
    grayscale_clasic(img_orig, img_gray_clasic, nr_pixeli);
    auto end_gc = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> timp_gc = end_gc - start_gc;

    auto start_ga = chrono::high_resolution_clock::now();
    grayscale_avx(img_orig, img_gray_avx, nr_pixeli);
    auto end_ga = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> timp_ga = end_ga - start_ga;

    bool imaginiIdentice = true;
    for(int i = 0; i < nr_pixeli * 4; i++)
    {
        if(img_gray_clasic[i] - img_gray_avx[i] != 0)
        {
            imaginiIdentice = false;
            break;
        }
    }
    if(imaginiIdentice)
        cout << "\t-> Status: Succes! Imaginile sunt identice!\n";
    else
        cout << "\t-> Status: !EROARE! Pixel diferit gasit!\n";
    cout << "\t-> Terminat! Timp Scalar: " << timp_gc.count()
        << " ms | Timp AVX: " << timp_ga.count() << " ms\n";
    cout << "\t-> SPEEDUP: " << timp_gc.count() / timp_ga.count() << " x\n\n";

    stbi_write_jpg("cluj_gray.jpg", latime, lungime, 4, img_gray_avx, 100);

    // NEGATIVE
    cout << "--- TEST 5: Negative ---" << endl;
    unsigned char* img_neg_clasic = new unsigned char[nr_pixeli * 4];
    unsigned char* img_neg_avx = new unsigned char[nr_pixeli * 4];

    auto start_nc = chrono::high_resolution_clock::now();
    negative_clasic(img_orig, img_neg_clasic, nr_pixeli);
    auto end_nc = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> timp_nc = end_nc - start_nc;
  
    auto start_na = chrono::high_resolution_clock::now();
    negative_avx(img_orig, img_neg_avx, nr_pixeli);
    auto end_na = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> timp_na = end_na - start_na;

    bool imaginiIdenticeNeg = true;
    for(int i = 0; i < nr_pixeli * 4; i++)
    {
        if(img_neg_clasic[i] - img_neg_avx[i] != 0)
        {
            imaginiIdenticeNeg = false;
            break;
        }
    }
    if(imaginiIdenticeNeg)
        cout << "\t-> Status: Succes! Imaginile sunt identice!\n";
    else
        cout << "\t-> Status: !EROARE! Pixel diferit gasit!\n";
    cout << "\t-> Terminat! Timp Scalar: " << timp_nc.count()
        << " ms | Timp AVX: " << timp_na.count() << " ms\n";
    cout << "\t-> SPEEDUP: " << timp_nc.count() / timp_na.count() << " x\n\n";

    stbi_write_jpg("cluj_neg.jpg", latime, lungime, 4, img_neg_avx, 100);

    // BLUR
    cout << "--- TEST 6: Blur ---" << endl;
    unsigned char* img_blur_clasic = new unsigned char[nr_pixeli * 4];
    unsigned char* img_blur_avx = new unsigned char[nr_pixeli * 4];
    unsigned char* tmp = new unsigned char[nr_pixeli * 4];

    auto start_bc = chrono::high_resolution_clock::now();
    blur_clasic(img_orig, tmp, img_blur_clasic, latime, lungime);
    auto end_bc = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> timp_bc = end_bc - start_bc;

    auto start_ba = chrono::high_resolution_clock::now();
    blur_avx(img_orig, tmp, img_blur_avx, latime, lungime);
    auto end_ba = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> timp_ba = end_ba - start_ba;

    cout<< "-> Test Corectitudine: (0 255 255)\n";
    __m256i r = formula_121(_mm256_setzero_si256(), _mm256_set1_epi8((char)255), _mm256_set1_epi8((char)255));
    unsigned char v[32];
    _mm256_storeu_si256((__m256i*)v, r);
    bool corect = true;
    for(int i = 0; i < 32; i++)
    {
        if(v[i] != 191)
        {
            corect = false;
            break;
        }
    }
    if(corect)
        cout << "\t-> Calculul valorilor vecinilor este corect!\n";
    else
        cout << "\t-> Calculul valorilor vecinilor este gresit!\n";

    bool imaginiIdenticeBlur = true;
    for(int i = 0; i < nr_pixeli * 4; i++)
    {
        if(img_blur_clasic[i] - img_blur_avx[i] != 0)
        {
            imaginiIdenticeBlur = false;
            break;
        }
    }
    if(imaginiIdenticeBlur)
        cout << "\t-> Status: Succes! Imaginile sunt identice!\n";
    else
        cout << "\t-> Status: !EROARE! Pixel diferit gasit!\n";
    cout << "\t-> Terminat! Timp Scalar: " << timp_bc.count()
        << " ms | Timp AVX: " << timp_ba.count() << " ms\n";
    cout << "\t-> SPEEDUP: " << timp_bc.count() / timp_ba.count() << " x\n\n";

    const int NR_TRECERI = 20;
    for (int k = 1; k < NR_TRECERI; k++)
    {
        blur_clasic(img_blur_clasic, tmp, img_blur_clasic, latime, lungime);
        blur_avx(img_blur_avx, tmp, img_blur_avx, latime, lungime);
    }


    stbi_write_jpg("cluj_blur.jpg", latime, lungime, 4, img_blur_avx, 100);

    stbi_image_free(img_orig);

    _aligned_free(A);
    _aligned_free(B);
    _aligned_free(C);
    _aligned_free(A_rand);
    _aligned_free(B_rand);
    _aligned_free(C_rand);
    _aligned_free(C_avx);
    _aligned_free(C_avx_rand);
    _aligned_free(buf_A);
    _aligned_free(buf_B);
    _aligned_free(buf_A_rand);
    _aligned_free(buf_B_rand);

    delete[] img_gray_clasic;
    delete[] img_gray_avx;
    delete[] img_neg_clasic;
    delete[] img_neg_avx;
    delete[] img_blur_clasic;
    delete[] img_blur_avx;
    delete[] tmp;
    
    return 0;
}