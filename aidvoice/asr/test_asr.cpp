// Reference AidVoice ASR sample kept for standalone SDK validation and profiling.

#include <iostream>
#include <vector>
#include <fstream>
#include <string>
#include <chrono>
#include <thread>
#include "aidlux/aidvoice/aidvoice_speech.hpp"

using namespace AidLux::AidVoice;
using namespace std;

#define use_file

int total_echo = 1;

class ASRCallbacksImpl : public ASRCallbacks
{
public:
    void onResult(const AsrResult &result) override
    {
        string asrResult = result.text;
        int sid = result.id;
        AsrStatus status = result.status;
        printf("============callback result ===============\n");
        std::cout << "sid: " << sid << std::endl;
        std::cout << "asrResult: \n"
                  << asrResult << std::endl;
        std::cout << "status: " << (int)status << std::endl;
        printf("===========================================\n\n");
        total_echo = sid;
    }

    void onError(const AsrError &error) override
    {
        int errCode = error.error_code;
        int errStatus = (int)error.status;
        string errMsg = error.message;
        printf("============error callback=================\n");
        std::cout << "errMsg: " << errMsg << std::endl;
        printf("===========================================\n\n");
    }
    ~ASRCallbacksImpl() = default;
};

int main()
{
    AidLux::AidVoice::FeatureConfig cfg;
    cfg.feature_type = FeatureType::TYPE_ASR;  
    cfg.model_type = ModelType::TYPE_SENSEVOICE;  
    auto asr = AidLux::AidVoice::create_asr(cfg);  
    if (!asr)
    {
        printf("create asr failure!\n");
        return EXIT_FAILURE;
    }
    asr->set_mode(ASRMode::TYPE_NOSTREAM);  
    std::string wave_path = "";
    if (cfg.model_type == ModelType::TYPE_SENSEVOICE)
    {
        wave_path = "../wav/zh_24s_16k.wav";
    }
    else
    {
        wave_path = "../wav/en_24s_16k.wav";
    }
    ASRCallbacksImpl *mASRCallbacks = new ASRCallbacksImpl();
    asr->set_callback(mASRCallbacks);

    int ret = asr->init();
    if (ret != EXIT_SUCCESS)
    {
        printf("asr init() failure!\n");
        return EXIT_FAILURE;
    }
    
    auto begin_time = std::chrono::high_resolution_clock::now();
#ifdef use_file
    // File mode is the simplest way to validate the SDK on-device.
    asr->set_echo_ms(15000);
    asr->set_step_ms(1000);
    ret = asr->write(wave_path);
    if (ret != EXIT_SUCCESS)
    {
        printf("asr write failure!\n");
        return EXIT_FAILURE;
    }

#else

    // Streaming mode shows how to feed raw PCM chunks manually.
    FILE *file = fopen(wave_path.c_str(), "r");
    fseek(file, 0, SEEK_END);
    size_t fileLen = ftell(file);
    fseek(file, 0, SEEK_SET);
    char *data = new char[fileLen];
    fread(data, 1, fileLen, file);
    const int per_frame_size = 1280 * 8;
    size_t readLen = 0;
    while (readLen < fileLen)
    {
        size_t curSize = per_frame_size;
        if (readLen + per_frame_size > fileLen)
        {
            curSize = fileLen - readLen;
        }

        asr->write(data + readLen, curSize);
        readLen += curSize;
    }

#endif
    ret = asr->stop();
    if (ret != EXIT_SUCCESS)
    {
        printf("asr stop failure!\n");
        return EXIT_FAILURE;
    }
    ret = asr->asr_destory();
    if (ret != EXIT_SUCCESS)
    {
        printf("asr asr_destory() failure!\n");
        return EXIT_FAILURE;
    }
    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> cost_time = end_time - begin_time;
    double total_time = cost_time.count();
    printf("\n=================time cost=================\n");
    printf("Main thread time cost : %f\n", total_time);
    printf("Read wav time cost : %f\n", asr->get_read_time());
    printf("Init time cost : %f\n", asr->get_init_time());
    printf("Substract feature time cost : %f\n", asr->get_character_time());
    printf("Total encoder invoke time cost : %f\n", asr->get_encoder_time());
    printf("Total decoder invoke time cost : %f\n", asr->get_decoder_time());
    printf("Average encoder invoke time : %f\n", asr->get_encoder_time() / total_echo);
    printf("Average decoder invoke time : %f\n", asr->get_decoder_time() / total_echo);
    printf("===========================================\n");
    return 0;
}
