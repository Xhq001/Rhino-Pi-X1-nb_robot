// Standalone C++ wrapper around AidVoice ASR that prints the final result
// in a machine-readable marker block for Python callers.

#include <iostream>
#include <string>
#include <fstream>
#include <thread>
#include <chrono>
#include <mutex>
#include "aidlux/aidvoice/aidvoice_speech.hpp"

using namespace AidLux::AidVoice;
using namespace std;

static std::mutex g_result_mutex;
static std::string g_final_text;
static bool g_has_result = false;

class ASRCallbacksImpl : public ASRCallbacks
{
public:
    void onResult(const AsrResult &result) override
    {
        {
            std::lock_guard<std::mutex> lock(g_result_mutex);
            if (!result.text.empty())
            {
                g_final_text = result.text;  // 始终保留最新一条
                g_has_result = true;
            }
        }

        // 调试日志保留
        std::cerr << "[DEBUG] sid=" << result.id
                  << ", status=" << (int)result.status
                  << ", text=" << result.text << std::endl;
    }

    void onError(const AsrError &error) override
    {
        std::cerr << "[ERROR] code=" << error.error_code
                  << ", status=" << (int)error.status
                  << ", msg=" << error.message << std::endl;
    }

    ~ASRCallbacksImpl() override = default;
};

int main(int argc, char *argv[])
{
    std::string wave_path;
    std::string result_path;

    // Parse a minimal CLI so the binary can be reused from Python and shell scripts.
    for (int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];
        if (arg == "--wav_path" && i + 1 < argc)
        {
            wave_path = argv[++i];
        }
        else if (arg == "--result_path" && i + 1 < argc)
        {
            result_path = argv[++i];
        }
    }

    if (wave_path.empty())
    {
        std::cerr << "Usage: " << argv[0]
                  << " --wav_path <wav_file> [--result_path result.txt]" << std::endl;
        return 1;
    }

    FeatureConfig cfg;
    cfg.feature_type = FeatureType::TYPE_ASR;
    cfg.model_type = ModelType::TYPE_SENSEVOICE;

    auto asr = AidLux::AidVoice::create_asr(cfg);
    if (!asr)
    {
        std::cerr << "create asr failure!" << std::endl;
        return 1;
    }

    asr->set_mode(ASRMode::TYPE_NOSTREAM);

    // Keep the callback on the heap because the upstream SDK examples use the
    // same lifetime pattern and it avoids destruction-order surprises.
    ASRCallbacksImpl *mASRCallbacks = new ASRCallbacksImpl();
    asr->set_callback(mASRCallbacks);

    int ret = asr->init();
    if (ret != EXIT_SUCCESS)
    {
        std::cerr << "asr init() failure!" << std::endl;
        return 1;
    }

    asr->set_echo_ms(15000);
    asr->set_step_ms(1000);

    ret = asr->write(wave_path);
    if (ret != EXIT_SUCCESS)
    {
        std::cerr << "asr write failure!" << std::endl;
        return 1;
    }

    ret = asr->stop();
    if (ret != EXIT_SUCCESS)
    {
        std::cerr << "asr stop failure!" << std::endl;
        return 1;
    }

    // Give the callback a short grace period so the final text is flushed.
    std::this_thread::sleep_for(std::chrono::milliseconds(300));

    std::string final_text;
    {
        std::lock_guard<std::mutex> lock(g_result_mutex);
        final_text = g_final_text;
    }

    // Emit a marked block first so the Python wrapper can extract the result
    // reliably even when debug logs are mixed into stdout/stderr.
    std::cout << "[[ASR_RESULT_BEGIN]]" << std::endl;
    std::cout << final_text << std::endl;
    std::cout << "[[ASR_RESULT_END]]" << std::endl;
    std::cout.flush();

    // Optionally mirror the final text to a file for workflows that prefer
    // filesystem-based handoff over stream parsing.
    if (!result_path.empty())
    {
        std::ofstream ofs(result_path);
        if (ofs.is_open())
        {
            ofs << final_text;
            ofs.close();
        }
        else
        {
            std::cerr << "[ERROR] cannot open result file: " << result_path << std::endl;
        }
    }

    // Explicitly destroy the ASR engine before exit so repeated subprocess
    // invocations do not leak SDK resources on long-running systems.
    ret = asr->asr_destory();
    if (ret != EXIT_SUCCESS)
    {
        std::cerr << "asr asr_destory() failure!" << std::endl;
        return 1;
    }

    return 0;
}
