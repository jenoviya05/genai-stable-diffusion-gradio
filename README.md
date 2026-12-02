## Ex 07 Prototype Development for Image Generation Using the Stable Diffusion Model and Gradio Framework

## DATE : 02/12/2026

### AIM:
To design and deploy a prototype application for image generation utilizing the Stable Diffusion model, integrated with the Gradio UI framework for interactive user engagement and evaluation.

### Problem Statement
Traditional text-to-image generation models require complex command-line execution, deep technical knowledge, and high-level programming interfaces, making them inaccessible to non-technical end users for real-time experimentation. There is a need for an intuitive, web-based prototype interface that integrates a pre-trained latent diffusion model with interactive controls—allowing users to dynamically adjust generation parameters (such as prompts, negative prompts, inference steps, and guidance scale) and visually evaluate image quality in real time.

### Design Steps
### Step 01 : Environment Setup & Model Initialization
Configure the GPU-accelerated runtime environment and install essential libraries (diffusers, transformers, accelerate, and gradio). Load the pre-trained runwayml/stable-diffusion-v1-5 pipeline using half-precision floating-point (float16) weights and enable attention slicing to optimize VRAM utilization and inference speed.

### Step 02 : Image Generation Pipeline Development
Define a backend Python inference function that accepts user-provided positive prompts, negative prompts, number of denoising steps, and classifier-free guidance scale values. Pass these inputs through the Stable Diffusion pipeline to iteratively denoise random latent noise into a high-resolution PIL image.

### Step 03 : Interactive UI Integration & Deployment
Build a modular web interface using Gradio Blocks containing input textboxes, parameter tuning sliders, and an output image display panel. Bind the trigger button to the backend generation function and launch the application with a shareable public URL for real-time user interaction and qualitative evaluation.

### PROGRAM:

~~~
!pip install -q diffusers transformers accelerate gradio

import torch
from diffusers import StableDiffusionPipeline

# Check GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load model
model_id = "runwayml/stable-diffusion-v1-5"
pipe = StableDiffusionPipeline.from_pretrained(
    model_id, 
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
)
pipe = pipe.to(device)

if device == "cuda":
    pipe.enable_attention_slicing()

print("Model loaded successfully! ✅")

def generate_image(prompt, negative_prompt, steps, guidance_scale):
    if not prompt.strip():
        return None
    
    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=int(steps),
        guidance_scale=float(guidance_scale)
    ).images[0]
    
    return image

import gradio as gr

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎨 Stable Diffusion Image Generator")
    gr.Markdown("Enter a text prompt below to generate an AI image using Stable Diffusion v1.5.")
    
    with gr.Row():
        with gr.Column():
            prompt_input = gr.Textbox(
                label="Prompt (What you want to see)", 
                placeholder="e.g., A futuristic cyberpunk city at night, neon lights, 4k resolution, realistic",
                lines=2
            )
            negative_prompt_input = gr.Textbox(
                label="Negative Prompt (What to avoid)", 
                value="blurry, low quality, distorted, extra limbs, ugly",
                lines=1
            )
            
            with gr.Accordion("Advanced Settings", open=False):
                steps_slider = gr.Slider(
                    minimum=10, maximum=50, value=25, step=1, 
                    label="Inference Steps"
                )
                guidance_slider = gr.Slider(
                    minimum=1.0, maximum=15.0, value=7.5, step=0.5, 
                    label="Guidance Scale"
                )
            
            generate_btn = gr.Button("Generate Image 🚀", variant="primary")
            
        with gr.Column():
            output_image = gr.Image(label="Generated Output", type="pil")

    generate_btn.click(
        fn=generate_image,
        inputs=[prompt_input, negative_prompt_input, steps_slider, guidance_slider],
        outputs=output_image
    )

demo.launch(share=True, debug=True)
~~~


### OUTPUT:

<img width="1917" height="1078" alt="Screenshot 2026-12-02 103057" src="https://github.com/user-attachments/assets/caba58ab-eaa7-455d-a36e-b0b0ac7c7f02" />

<img width="1911" height="822" alt="Screenshot 2026-12-02 103508" src="https://github.com/user-attachments/assets/dd54baf6-2321-4326-bcd0-499a24c96eb3" />

<img width="1912" height="972" alt="Screenshot 2026-12-02 103454" src="https://github.com/user-attachments/assets/6ab74272-3042-451e-a065-a6257c3b30df" />



### Result
Thus, a prototype text-to-image generation web application was successfully designed and deployed by integrating the Stable Diffusion v1.5 model with the Gradio UI framework. The application generated accurate, high-quality images from user text prompts in real time and allowed effective evaluation across varying inference steps and guidance scales.
