/*
 * Citeste potentiometrul de pe JA1/JA7 (XADC, canalul VAUX14) si trimite valoarea
 * pe UART-ul USB (115200 baud, 8N1), cate o linie: "Potentiometru: 1234 | nivel 3/4\r\n".
 * Pe LED-urile LD0..LD3 afiseaza nivelul (1..4); LD0 e mereu aprins.
 */
#include <stdlib.h>
#include "xparameters.h"
#include "xsysmon.h"
#include "xil_printf.h"
#include "sleep.h"

/* Daca in block design ai pus si AXI GPIO pe LED-uri, codul il foloseste automat */
#ifdef XPAR_AXI_GPIO_0_BASEADDR
#include "xgpio.h"
#define ARE_LEDURI 1
#endif

#define CANAL_POT     (XSM_CH_AUX_MIN + 14)  /* VAUX14 = JA1 (+) / JA7 (-) */
#define PRAG_ZGOMOT   16    /* ignoram variatiile mai mici de 16 (din 4096) */
#define PERIOADA_MS   20    /* 50 de citiri pe secunda */
#define TRIMITE_MEREU 25    /* retrimitem valoarea macar o data la 25 de citiri (0,5 s) */

static XSysMon xadc;
#ifdef ARE_LEDURI
static XGpio leduri;
#endif

int main(void)
{
    XSysMon_Config *cfg;

    /* Vitis clasic (pana la 2023.1) cauta perifericul dupa ID,
       Vitis Unified (2023.2+, "SDT") dupa adresa de baza */
#ifndef SDT
    cfg = XSysMon_LookupConfig(XPAR_XADC_WIZ_0_DEVICE_ID);
#else
    cfg = XSysMon_LookupConfig(XPAR_XADC_WIZ_0_BASEADDR);
#endif
    if (cfg == NULL || XSysMon_CfgInitialize(&xadc, cfg, cfg->BaseAddress) != XST_SUCCESS)
    {
        xil_printf("Eroare: XADC nu a putut fi initializat\r\n");
        return -1;
    }

#ifdef ARE_LEDURI
#ifndef SDT
    XGpio_Initialize(&leduri, XPAR_AXI_GPIO_0_DEVICE_ID);
#else
    XGpio_Initialize(&leduri, XPAR_AXI_GPIO_0_BASEADDR);
#endif
    XGpio_SetDataDirection(&leduri, 1, 0x0);   /* canalul 1, toti pinii pe iesire */
#endif

    int ultima = -1000;       /* ultima valoare trimisa */
    int fara_trimitere = 0;   /* cate citiri au trecut de la ultima trimitere */

    while (1)
    {
        /* Registrul are 16 biti, iar rezultatul pe 12 biti sta in bitii de sus */
        int valoare = XSysMon_GetAdcData(&xadc, CANAL_POT) >> 4;   /* 0..4095 */

        /* 4 niveluri egale: 0..1023 -> 0, 1024..2047 -> 1, 2048..3071 -> 2, 3072..4095 -> 3 */
        int nivel = (valoare * 4) / 4096;

        fara_trimitere++;
        if (abs(valoare - ultima) > PRAG_ZGOMOT || fara_trimitere >= TRIMITE_MEREU)
        {
            xil_printf("Potentiometru: %4d | nivel %d/4\r\n", valoare, nivel + 1);
            ultima = valoare;
            fara_trimitere = 0;
        }

#ifdef ARE_LEDURI
        /* Bara de nivel pe LD0..LD3: intre 1 si 4 LED-uri aprinse, LD0 mereu aprins
           nivel 0 -> 0001, nivel 1 -> 0011, nivel 2 -> 0111, nivel 3 -> 1111 */
        XGpio_DiscreteWrite(&leduri, 1, (1u << (nivel + 1)) - 1);
#endif

        usleep(PERIOADA_MS * 1000);
    }

    return 0;
}