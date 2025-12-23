import torch
import numpy as np

CPP_TEMPLATE = """
#ifndef NGN_MODEL_H
#define NGN_MODEL_H

#include <math.h>

// NGN Model Parameters
#define INPUT_LENGTH {spatial_dim}
#define NUM_CLASSES {num_classes}
#define STEPS {steps}

// Weights
{weight_definitions}

// Activation Functions
inline float silu(float x) {{
    return x / (1.0f + expf(-x));
}}

inline float sigmoid(float x) {{
    return 1.0f / (1.0f + expf(-x));
}}

inline float tanh_custom(float x) {{
    return tanhf(x);
}}

// 1D Convolution (Naive implementation for MVP)
void conv1d(const float* input, float* output, const float* weight, const float* bias, 
            int in_c, int out_c, int len, int kernel_size, int pad, int stride) {{
    for (int oc = 0; oc < out_c; oc++) {{
        for (int i = 0; i < len; i++) {{
            float sum = 0;
            if (bias) sum = bias[oc];
            
            for (int ic = 0; ic < in_c; ic++) {{
                for (int k = 0; k < kernel_size; k++) {{
                    int idx = i * stride - pad + k;
                    if (idx >= 0 && idx < len) {{
                       sum += input[ic * len + idx] * weight[oc * in_c * kernel_size + ic * kernel_size + k];
                    }}
                }}
            }}
            output[oc * len + i] = sum;
        }}
    }}
}}

// GroupNorm (Simplified for MVP - assuming Group=Channel for now or standard normalization)
void group_norm(float* x, const float* gamma, const float* beta, int channels, int len, int num_groups) {{
    int channels_per_group = channels / num_groups;
    for (int g = 0; g < num_groups; g++) {{
        // Compute Mean/Var
        float mean = 0;
        float var = 0;
        int count = channels_per_group * len;
        
        for (int c = 0; c < channels_per_group; c++) {{
            int ch = g * channels_per_group + c;
            for (int i = 0; i < len; i++) {{
                float val = x[ch * len + i];
                mean += val;
                var += val * val;
            }}
        }}
        mean /= count;
        var = (var / count) - (mean * mean);
        float std = sqrtf(var + 1e-5f);
        
        // Normalize
        for (int c = 0; c < channels_per_group; c++) {{
            int ch = g * channels_per_group + c;
            for (int i = 0; i < len; i++) {{
                float val = x[ch * len + i];
                x[ch * len + i] = ((val - mean) / std) * gamma[ch] + beta[ch];
            }}
        }}
    }}
}}

// Astrocyte Layer Update
void astrocyte_update(float* u, const float* injection, const float* lower_u, 
                      float D, float r, float kappa, float alpha, float psi, int len, int layer_idx) {{
    // Diff + Reaction + Injection + Coupling
    
    float du[INPUT_LENGTH]; 
    
    for (int i = 0; i < len; i++) {{
        // Laplacian [1, -2, 1]
        float left = (i > 0) ? u[i-1] : 0;
        float right = (i < len-1) ? u[i+1] : 0;
        float center = u[i];
        float lap = left + right - 2 * center;
        
        // Reaction
        float react = r * center * (1.0f - center / kappa);
        
        // Injection (Simplified: already scalar per cell)
        float inj = alpha * injection[i];
        
        // Coupling (Simplified 3x3 kernel [0.2, 0.6, 0.2] or similar)
        float coup = 0;
        if (layer_idx > 0 && lower_u) {{
             float l_left = (i > 0) ? lower_u[i-1] : 0;
             float l_right = (i < len-1) ? lower_u[i+1] : 0;
             float l_center = lower_u[i];
             // Hardcoded kernel weights for MVP
             coup = psi * (0.2f * l_left + 0.6f * l_center + 0.2f * l_right);
        }}
        
        float val = D * lap + react + inj + coup;
        
        // Clamp du
        if (val > 0.08f) val = 0.08f;
        if (val < -0.08f) val = -0.08f;
        
        du[i] = val;
    }}
    
    // Update
    for (int i = 0; i < len; i++) {{
        u[i] += 0.1f * du[i]; // dt = 0.1
        if (u[i] < 0) u[i] = 0;
        if (u[i] > 1.8f * kappa) u[i] = 1.8f * kappa;
    }}
}}

// Main Inference Function
void ngn_inference(const float* input, float* output_probs) {{
    // Buffers
    static float backbone_out[32 * INPUT_LENGTH];
    static float b3[8 * INPUT_LENGTH]; 
    static float b5[8 * INPUT_LENGTH];
    static float b7[16 * INPUT_LENGTH];
    
    // --- Backbone Execution ---
    // Branch 3
    conv1d(input, b3, w_backbone_branch3_0_weight, w_backbone_branch3_0_bias, 1, 8, INPUT_LENGTH, 3, 1, 1);
    group_norm(b3, w_backbone_branch3_1_weight, w_backbone_branch3_1_bias, 8, INPUT_LENGTH, 4);
    for(int i=0; i<8*INPUT_LENGTH; i++) b3[i] = silu(b3[i]);
    
    // Branch 5
    conv1d(input, b5, w_backbone_branch5_0_weight, w_backbone_branch5_0_bias, 1, 8, INPUT_LENGTH, 5, 2, 1);
    group_norm(b5, w_backbone_branch5_1_weight, w_backbone_branch5_1_bias, 8, INPUT_LENGTH, 4);
    for(int i=0; i<8*INPUT_LENGTH; i++) b5[i] = silu(b5[i]);
    
    // Branch 7
    conv1d(input, b7, w_backbone_branch7_0_weight, w_backbone_branch7_0_bias, 1, 16, INPUT_LENGTH, 7, 3, 1);
    group_norm(b7, w_backbone_branch7_1_weight, w_backbone_branch7_1_bias, 16, INPUT_LENGTH, 8);
    for(int i=0; i<16*INPUT_LENGTH; i++) b7[i] = silu(b7[i]);
    
    // Concat Logic: b3[0-7], b5[0-7], b7[0-15]
    static float concat_buf[32 * INPUT_LENGTH];
    // Copy b3
    for(int c=0; c<8; c++) for(int i=0; i<INPUT_LENGTH; i++) concat_buf[c*INPUT_LENGTH+i] = b3[c*INPUT_LENGTH+i];
    // Copy b5
    for(int c=0; c<8; c++) for(int i=0; i<INPUT_LENGTH; i++) concat_buf[(8+c)*INPUT_LENGTH+i] = b5[c*INPUT_LENGTH+i];
    // Copy b7
    for(int c=0; c<16; c++) for(int i=0; i<INPUT_LENGTH; i++) concat_buf[(16+c)*INPUT_LENGTH+i] = b7[c*INPUT_LENGTH+i];
    
    // Fusion
    conv1d(concat_buf, backbone_out, w_backbone_fusion_0_weight, w_backbone_fusion_0_bias, 32, 32, INPUT_LENGTH, 1, 0, 1);
    group_norm(backbone_out, w_backbone_fusion_1_weight, w_backbone_fusion_1_bias, 32, INPUT_LENGTH, 8);
    for(int i=0; i<32*INPUT_LENGTH; i++) backbone_out[i] = silu(backbone_out[i]);
    
    // --- Astrocyte Dynamics ---
    static float u[3][INPUT_LENGTH];
    // Initialize u (0.1)
    for(int l=0; l<3; l++) for(int i=0; i<INPUT_LENGTH; i++) u[l][i] = 0.1f;
    
    // Injections
    static float inj[3][INPUT_LENGTH];
    conv1d(backbone_out, inj[0], w_injection_projectors_0_weight, w_injection_projectors_0_bias, 32, 1, INPUT_LENGTH, 1, 0, 1);
    conv1d(backbone_out, inj[1], w_injection_projectors_1_weight, w_injection_projectors_1_bias, 32, 1, INPUT_LENGTH, 1, 0, 1);
    conv1d(backbone_out, inj[2], w_injection_projectors_2_weight, w_injection_projectors_2_bias, 32, 1, INPUT_LENGTH, 1, 0, 1);
    
    // Rollout
    float D[3];
    D[0] = *p_w_astro_layers_0_D; 
    D[1] = *p_w_astro_layers_1_D;
    D[2] = *p_w_astro_layers_2_D;
    
    float r = *p_w_astro_layers_0_r; 
    float alpha = *p_w_astro_layers_0_alpha_scale;
    
    for(int s=0; s<STEPS; s++) {{
        astrocyte_update(u[0], inj[0], 0,    D[0], r, 1.0, alpha, 0.05, INPUT_LENGTH, 0);
        astrocyte_update(u[1], inj[1], u[0], D[1], r, 1.0, alpha, 0.05, INPUT_LENGTH, 1);
        astrocyte_update(u[2], inj[2], u[1], D[2], r, 1.0, alpha, 0.05, INPUT_LENGTH, 2);
    }}
    
    // --- Modulation (Glial -> Neural) ---
    static float M[INPUT_LENGTH];
    for(int i=0; i<INPUT_LENGTH; i++) M[i] = 0;
    
    float weights[3] = {{0.5f, 0.3f, 0.2f}};
    
    for(int l=0; l<3; l++) {{
        // Find Min/Max for N(u)
        float min_val = u[l][0];
        float max_val = u[l][0];
        for(int i=1; i<INPUT_LENGTH; i++) {{
            if(u[l][i] < min_val) min_val = u[l][i];
            if(u[l][i] > max_val) max_val = u[l][i];
        }}
        
        float range = max_val - min_val + 1e-6f;
        
        static float N_u[INPUT_LENGTH];
        for(int i=0; i<INPUT_LENGTH; i++) N_u[i] = (u[l][i] - min_val) / range;
        
        // AvgPool Variance
        static float AvgN[INPUT_LENGTH];
        for(int i=0; i<INPUT_LENGTH; i++) {{
            float sum = 0;
            int count = 0;
            for(int k=-1; k<=1; k++) {{
                int idx = i + k;
                if(idx >= 0 && idx < INPUT_LENGTH) {{
                    sum += N_u[idx];
                    count++;
                }}
            }}
            AvgN[i] = sum / count; 
        }}
        
        for(int i=0; i<INPUT_LENGTH; i++) {{
             float val = N_u[i];
             float m_l = 1.0f + 0.4f * tanh_custom(2.0f * (val - 0.5f));
             float v = AvgN[i] - val;
             float m_c = m_l + 0.2f * v;
             
             if(m_c < 0.7f) m_c = 0.7f;
             if(m_c > 1.3f) m_c = 1.3f;
             
             M[i] += weights[l] * m_c;
        }}
    }}
    
    // Apply Modulation
    for(int c=0; c<32; c++) {{
        for(int i=0; i<INPUT_LENGTH; i++) {{
            backbone_out[c*INPUT_LENGTH + i] *= M[i];
        }}
    }}
    
    // Classifier (AvgPool + Linear)
    float pooled[32];
    for(int c=0; c<32; c++) {{
        float sum = 0;
        for(int i=0; i<INPUT_LENGTH; i++) sum += backbone_out[c*INPUT_LENGTH + i]; 
        pooled[c] = sum / INPUT_LENGTH;
    }}
    
    // Linear 1
    float l1[16];
    for(int i=0; i<16; i++) {{
        float sum = w_classifier_0_bias[i];
        for(int j=0; j<32; j++) sum += pooled[j] * w_classifier_0_weight[i * 32 + j];
        l1[i] = silu(sum);
    }}
    
    // Linear 2
    for(int i=0; i<NUM_CLASSES; i++) {{
        float sum = w_classifier_2_bias[i];
        for(int j=0; j<16; j++) sum += l1[j] * w_classifier_2_weight[i * 16 + j];
        output_probs[i] = sum;
    }}
}}

#endif
"""

def export_to_cpp(model, spatial_dim=128):
    state_dict = model.state_dict()
    weight_defs = ""
    
    for name, param in state_dict.items():
        # Clean name for C variable
        var_name = "w_" + name.replace(".", "_")
        
        # Flatten
        data = param.cpu().detach().numpy().flatten()
        
        # Create C array
        array_str = ", ".join([f"{x:.6f}f" for x in data])
        
        weight_defs += f"const float {var_name}[] = {{{array_str}}};\n"
        # Also create a pointer alias 'p_var_name' if it's a scalar parameter for easier access in loop
        if len(data) == 1:
             weight_defs += f"const float* p_{var_name} = {var_name};\n"

    # Fill Template
    code = CPP_TEMPLATE.format(
        spatial_dim=spatial_dim,
        num_classes=2, # Hardcoded for now
        steps=5,
        weight_definitions=weight_defs
    )
    
    return code
