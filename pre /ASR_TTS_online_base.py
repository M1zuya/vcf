import os
from paddlespeech.cli.asr.infer import ASRExecutor
from paddlespeech.cli.text.infer import TextExecutor
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from modelscope.models.audio.tts import SambertHifigan
from scipy.io import wavfile
import numpy as np
from wav_transform import pcm2float
import io



class TTSSambertOnlineBase():
    def __init__(self):
        self.fs = 16000
        model_dir = "/home/tianxuze/StyleSync_PyTorch/vh_platform/sambert_sushi/pretrain_work_dir_2000"
        custom_infer_abs = {
            'voice_name':
            'F7',
            'am_ckpt':
            os.path.join(model_dir, 'tmp_am', 'ckpt'),
            'am_config':
            os.path.join(model_dir, 'tmp_am', 'config.yaml'),
            'voc_ckpt':
            os.path.join(model_dir, 'orig_model', 'basemodel_16k', 'hifigan', 'ckpt'),
            'voc_config':
            os.path.join(model_dir, 'orig_model', 'basemodel_16k', 'hifigan',
                    'config.yaml'),
            'audio_config':
            os.path.join(model_dir, 'data', 'audio_config.yaml'),
            'se_file':
            os.path.join(model_dir, 'data', 'se', 'se.npy')
        }
        kwargs = {'custom_ckpt': custom_infer_abs}

        model_id = SambertHifigan(os.path.join(model_dir, "orig_model"), **kwargs)

        self.inference = pipeline(task=Tasks.text_to_speech, model=model_id)
    
    def get_tts_result(self, sentence):
        output = self.inference(input=sentence)
        # print(type(output['output_wav']), '-----')
        _, wavs = wavfile.read(io.BytesIO(output["output_wav"]))  #int16
        wavs = np.expand_dims(wavs, axis=1)
        return pcm2float(wavs), wavs, self.fs

class ASROnlineBase:
    def __init__(self):
        self.asr_init_path = os.path.join("speech_server", "demo.wav")
        
        self.asr_model = ASRExecutor()
        self.asr_name = "conformer_wenetspeech"
        self.warm_up_asrmodel(self.asr_init_path)

    def warm_up_asrmodel(self, asr_init_path):
        # asr model初始化
        self.asr_model(
            asr_init_path,
            model=self.asr_name,
            lang='zh',
            sample_rate=16000,
            force_yes=True)

    def speech2text(self, audio_bytes):  # int16
        self.asr_model.preprocess(self.asr_name, audio_bytes)
        self.asr_model.infer(self.asr_name)
        res = self.asr_model.postprocess()
        return res

class PuncOnlineBase:
    def __init__(self):
        self.punc_model = TextExecutor()
        self.punc_name = "ernie_linear_p7_wudao"
        self.warm_up_puncmodel()
    
    def warm_up_puncmodel(self):
        self.punc_model(
            text="吃葡萄不吐葡萄皮不吃葡萄倒吐葡萄皮", 
            task='punc', 
            model=self.punc_name, 
            lang='zh'
        )
    
    def text2punctext(self, text):
        self.punc_model.preprocess(text)
        self.punc_model.infer()
        res = self.punc_model.postprocess()
        return res

class BartOnlineBase:
    def __init__(self):
        model_id = 'damo/nlp_bart_text-error-correction_chinese'
        self.model = pipeline(Tasks.text_error_correction, model=model_id, model_revision='v1.0.1')
    
    def bart_tecc(self, text):
        res = self.model(text)
        return res['output']