import os
import subprocess
import gradio as gr
import urllib.request
from TTS.api import TTS
import torch

# Global Initialization
os.environ["COQUI_TOS_AGREED"] = "1"
tts_coqui = None

# Download sample avatars if they don't exist
sample_avatars = ["sample_female.jpg", "sample_male.jpg"]
if not os.path.exists(sample_avatars[0]):
    try:
        urllib.request.urlretrieve("https://images.unsplash.com/photo-1544005313-94ddf0286df2?q=80&w=256&auto=format&fit=crop", sample_avatars[0])
        urllib.request.urlretrieve("https://images.unsplash.com/photo-1506794778202-cad84cf45f1d?q=80&w=256&auto=format&fit=crop", sample_avatars[1])
    except Exception as e:
        print(f"Warning: Could not download sample avatars: {e}")


def synthesize_piper(text, voice_choice):
    """Generate TTS using Piper via subprocess."""
    output_audio = "piper_output.wav"
    model_path = ""
    if voice_choice == "Siri/Alexa-like (Female)":
        model_path = "piper_models/en_US-amy-medium.onnx"
    else:
        model_path = "piper_models/en_US-ryan-medium.onnx"
    
    # Run Piper executable
    if os.path.exists("piper"): 
        piper_cmd = f"echo '{text}' | ./piper --model {model_path} --output_file {output_audio}"
    else:
        piper_cmd = f"echo '{text}' | piper --model {model_path} --output_file {output_audio}"
        
    try:
        subprocess.run(piper_cmd, shell=True, check=True)
        return output_audio
    except subprocess.CalledProcessError as e:
        return f"Error with Piper TTS: {e}"


def synthesize_xtts(text, ref_audio):
    """Generate Voice Clone using Coqui XTTS."""
    global tts_coqui
    if tts_coqui is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading XTTS Model on {device}...")
        tts_coqui = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    
    output_audio = "xtts_output.wav"
    try:
        tts_coqui.tts_to_file(text=text, speaker_wav=ref_audio, language="en", file_path=output_audio)
        return output_audio
    except Exception as e:
        return f"Error with Voice Cloning: {e}"


def run_musetalk(avatar_image_path, audio_path, emotion, intensity):
    """Run MuseTalk inference."""
    output_video = "musetalk_output.mp4"
    
    # MuseTalk doesn't use emotion/intensity natively, so we print it to show the UI captures it
    print(f"--- FAKE EMOTION LOG: Applying {emotion} at {intensity}% (Not supported by generic MuseTalk) ---")
    
    # Ensure paths are absolute for safety inside subfolder
    abs_avatar = os.path.abspath(avatar_image_path)
    abs_audio = os.path.abspath(audio_path)
    
    # MuseTalk expects bounding box shift, 0 is default
    inference_cmd = [
        "python", "-m", "scripts.inference",
        "--video", abs_avatar,
        "--audio", abs_audio,
        "--bbox_shift", "0",
        "--result_dir", "../results"
    ]
    
    print("Running MuseTalk inference...")
    try:
        # Run inside MuseTalk folder
        if os.path.exists("MuseTalk"):
            subprocess.run(inference_cmd, cwd="MuseTalk", check=True)
            # Find the output video in the results folder
            # MuseTalk creates an output named something like <video_name>_<audio_name>.mp4
            # We'll just grab the most recent mp4 in the results dir
            import glob
            list_of_files = glob.glob('./results/*.mp4')
            if list_of_files:
                latest_file = max(list_of_files, key=os.path.getctime)
                return latest_file
            else:
                return "Error: MuseTalk ran, but no output video found."
        else:
            return "Error: MuseTalk folder not found. Did you run setup_demo2.sh?"
    except Exception as e:
        return f"Error with MuseTalk: {e}"


def process_pipeline(avatar_choice, custom_avatar, audio_mode, text_input, predefined_voice, ref_audio, direct_audio, emotion, intensity):
    # Determine avatar
    avatar_path = custom_avatar if custom_avatar else avatar_choice
    if not avatar_path:
        return None, "Error: No avatar selected."
    
    # Determine final audio file
    final_audio_path = None
    if audio_mode == "Text-to-Speech (Predefined Piper)":
        if not text_input:
            return None, "Error: Text input is empty."
        final_audio_path = synthesize_piper(text_input, predefined_voice)
    elif audio_mode == "Voice Cloning (XTTS)":
        if not text_input or not ref_audio:
            return None, "Error: Text input or Reference Audio is missing."
        final_audio_path = synthesize_xtts(text_input, ref_audio)
    elif audio_mode == "Direct Audio Upload":
        if not direct_audio:
            return None, "Error: Direct Audio is missing."
        final_audio_path = direct_audio
        
    if final_audio_path is None or final_audio_path.startswith("Error"):
        return None, final_audio_path

    # Run lip sync
    video_result = run_musetalk(avatar_path, final_audio_path, emotion, intensity)
    
    if video_result.startswith("Error"):
        return None, video_result
    
    return video_result, "Success!"



# Gradio UI Configuration
with gr.Blocks(title="VDAM AI Studio - Demo 2") as demo:
    gr.Markdown("# VDAM AI Studio 🎙️📹 (Demo 2: Piper + MuseTalk)")
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 1. Character Selection")
            avatar_choice = gr.Radio(choices=sample_avatars, label="Built-in Avatars", value=sample_avatars[0] if os.path.exists(sample_avatars[0]) else None)
            custom_avatar = gr.Image(type="filepath", label="Upload Custom Avatar (Optional. Overrides built-in selection)")
            
            gr.Markdown("### 2. Audio Input")
            audio_mode = gr.Radio(choices=[
                "Text-to-Speech (Predefined Piper)", 
                "Voice Cloning (XTTS)", 
                "Direct Audio Upload"
            ], value="Text-to-Speech (Predefined Piper)", label="Audio Generation Mode")
            
            with gr.Group() as tts_group:
                text_input = gr.Textbox(label="Text Input", placeholder="Type what the avatar should say...")
                predefined_voice = gr.Dropdown(choices=["Siri/Alexa-like (Female)", "Generic Male (Piper)"], value="Siri/Alexa-like (Female)", label="Predefined Voice Sets")
                ref_audio = gr.Audio(type="filepath", label="Reference Audio for Cloning (Only used for Voice Cloning mode)")
                
            with gr.Group() as direct_audio_group:
                direct_audio = gr.Audio(type="filepath", label="Direct Audio Upload")
                
            gr.Markdown("### 3. Animation Settings")
            emotion = gr.Dropdown(choices=["Neutral", "Happy", "Sad", "Angry", "Surprise"], value="Neutral", label="Emotion Specification")
            intensity = gr.Slider(minimum=0, maximum=100, step=1, value=50, label="Emotion Intensity (%)")
            
        with gr.Column(scale=1):
            gr.Markdown("### Output")
            generate_btn = gr.Button("Generate Lip-Sync Video", variant="primary")
            output_video = gr.Video(label="Generated Output")
            status_text = gr.Textbox(label="Status", interactive=False)

    def update_visibility(mode):
        if mode == "Text-to-Speech (Predefined Piper)":
            return gr.update(visible=True), gr.update(visible=True), gr.update(visible=False), gr.update(visible=False)
        elif mode == "Voice Cloning (XTTS)":
            return gr.update(visible=True), gr.update(visible=False), gr.update(visible=True), gr.update(visible=False)
        else: # Direct
            return gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=True)

    audio_mode.change(update_visibility, inputs=audio_mode, outputs=[text_input, predefined_voice, ref_audio, direct_audio])

    generate_btn.click(
        fn=process_pipeline,
        inputs=[avatar_choice, custom_avatar, audio_mode, text_input, predefined_voice, ref_audio, direct_audio, emotion, intensity],
        outputs=[output_video, status_text]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", share=True)
