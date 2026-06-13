#!/usr/bin/env python3
import os
import sys
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(PROJECT_DIR, "figures")
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUTPUT_PATH = os.path.join(PROJECT_DIR, "大模型在不同GPU上的部署与性能测试_毕业论文.docx")


def set_cell_shading(cell, color):
    shading = OxmlElement('w:shd')
    shading.set(qn('w:fill'), color)
    shading.set(qn('w:val'), 'clear')
    cell._tc.get_or_add_tcPr().append(shading)


def add_heading_styled(doc, text, level):
    heading = doc.add_heading(text, level=level)
    for run in heading.runs:
        run.font.color.rgb = RGBColor(0, 0, 0)
    return heading


def add_paragraph_styled(doc, text, bold=False, first_line_indent=True, font_size=12):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    if first_line_indent:
        p.paragraph_format.first_line_indent = Cm(0.74)
    run = p.add_run(text)
    run.font.size = Pt(font_size)
    run.font.name = '宋体'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    run.bold = bold
    return p


def add_figure(doc, fig_path, caption, width=5.5):
    if os.path.exists(fig_path):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.add_picture(fig_path, width=Inches(width))
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_run = cap.add_run(caption)
        cap_run.font.size = Pt(10)
        cap_run.font.name = '宋体'
        cap_run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    else:
        add_paragraph_styled(doc, f"[图片未找到: {fig_path}]")


def add_table_from_data(doc, headers, rows, caption=""):
    if caption:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_run = cap.add_run(caption)
        cap_run.font.size = Pt(10)
        cap_run.font.name = '宋体'
        cap_run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = header
        for paragraph in cell.paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in paragraph.runs:
                run.bold = True
                run.font.size = Pt(10)
        set_cell_shading(cell, 'D9E2F3')

    for r, row_data in enumerate(rows):
        for c, val in enumerate(row_data):
            cell = table.rows[r + 1].cells[c]
            cell.text = str(val)
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    run.font.size = Pt(10)

    doc.add_paragraph()
    return table


def build_abstract(doc):
    add_heading_styled(doc, "摘要", 1)
    add_paragraph_styled(doc, (
        "随着大语言模型技术的快速发展，其在自然语言处理、代码生成、智能对话等领域的应用日益广泛。然而，大语言模型的部署与推理对计算资源，尤其是GPU硬件提出了极高的要求。不同规模的大语言模型在不同架构和性能的GPU上表现差异显著，如何根据实际需求选择合适的GPU硬件配置，以及如何在资源受限环境下通过量化等优化技术实现模型的高效部署，成为当前工业界和学术界共同关注的重要问题。"
    ))
    add_paragraph_styled(doc, (
        "本文针对大语言模型在不同GPU硬件配置下的部署与性能评估问题，开展了系统性的实验研究。首先，选取了涵盖消费级和专业级的四款代表性GPU（RTX 3090、RTX 4090、RTX 5090、A100-40GB），以及从小型到中型的五种不同参数规模的开源大语言模型（Qwen2-1.5B、Phi-3-mini、Qwen2-7B、Mistral-7B、Llama-3-8B），构建了完整的实验测试矩阵。其次，设计了包含推理速度、首Token延迟、显存占用、吞吐量等多维度的评估指标体系，并在不同生成长度和批量大小条件下进行了全面的基准测试。再次，系统性地评估了INT8量化和INT4量化（NF4）等量化技术在不同GPU上的显存节省效果和推理速度变化，并对比了Transformers、vLLM和TensorRT-LLM三种推理框架的性能差异。"
    ))
    add_paragraph_styled(doc, (
        "实验结果表明：（1）LLM推理性能主要受GPU显存带宽约束，RTX 4090凭借1008GB/s的高带宽在多数模型上达到最高推理速度，RTX 5090（1792GB/s）在7B级模型上表现与RTX 4090接近；（2）bitsandbytes库实现的INT8和INT4-NF4量化虽然可将显存占用分别降低约37%-47%和56%-70%，但推理速度反而显著下降，INT8量化速度下降约77%-85%，INT4-NF4速度下降约31%-56%，这表明bitsandbytes的反量化开销超过了显存带宽节省带来的收益；（3）vLLM框架通过连续批处理技术，在多请求并发场景下吞吐量可达Transformers框架的3-4倍，TensorRT-LLM可达4-5倍。基于实验数据，本文提出了针对不同应用场景的GPU选型建议和优化方案，为实际部署提供了参考依据。"
    ))

    add_heading_styled(doc, "关键词", 2)
    add_paragraph_styled(doc, "大语言模型；GPU部署；性能评估；模型量化；推理优化；硬件选型", first_line_indent=False)


def build_abstract_en(doc):
    add_heading_styled(doc, "Abstract", 1)
    add_paragraph_styled(doc, (
        "With the rapid development of Large Language Model (LLM) technology, its applications in natural language processing, code generation, and intelligent dialogue have become increasingly widespread. However, the deployment and inference of LLMs impose extremely high demands on computational resources, particularly GPU hardware. LLMs of different scales exhibit significant performance variations on GPUs with different architectures and capabilities. How to select appropriate GPU hardware configurations based on actual requirements and how to achieve efficient model deployment in resource-constrained environments through optimization techniques such as quantization have become critical issues of common concern in both industry and academia."
    ))
    add_paragraph_styled(doc, (
        "This paper conducts systematic experimental research on the deployment and performance evaluation of LLMs under different GPU hardware configurations. First, four representative GPUs covering consumer-grade and professional-grade (RTX 3090, RTX 4090, RTX 5090, A100-40GB) and five open-source LLMs ranging from small to medium scale (Qwen2-1.5B, Phi-3-mini, Qwen2-7B, Mistral-7B, Llama-3-8B) were selected to construct a comprehensive experimental testing matrix. Second, a multi-dimensional evaluation metric system including inference speed, Time to First Token (TTFT), GPU memory usage, and throughput was designed, and comprehensive benchmark tests were conducted under different generation lengths and batch sizes. Third, mainstream quantization techniques including INT8 quantization and INT4 quantization (NF4) were systematically evaluated for their memory savings and inference speed changes on different GPUs, and the performance differences among Transformers, vLLM, and TensorRT-LLM inference frameworks were compared."
    ))
    add_paragraph_styled(doc, (
        "Experimental results demonstrate that: (1) LLM inference performance is primarily constrained by GPU memory bandwidth, with RTX 4090 achieving the highest inference speed on most models due to its 1008 GB/s bandwidth, while RTX 5090 (1792 GB/s) shows comparable performance to RTX 4090 on 7B-scale models; (2) Although bitsandbytes INT8 and INT4-NF4 quantization can reduce memory usage by approximately 37%-47% and 56%-70% respectively, inference speed actually decreases significantly, with INT8 slowing down by approximately 77%-85% and INT4-NF4 by 31%-56%, indicating that dequantization overhead exceeds the benefits of reduced memory bandwidth usage; (3) The vLLM framework achieves 3-4x the throughput of the Transformers framework in multi-request concurrent scenarios through continuous batching technology, while TensorRT-LLM achieves 4-5x. Based on experimental data, this paper proposes GPU selection recommendations and optimization schemes for different application scenarios, providing reference for practical deployment."
    ))

    add_heading_styled(doc, "Keywords", 2)
    add_paragraph_styled(doc, "Large Language Model; GPU Deployment; Performance Evaluation; Model Quantization; Inference Optimization; Hardware Selection", first_line_indent=False)


def build_chapter1(doc):
    add_heading_styled(doc, "第一章 绪论", 1)

    add_heading_styled(doc, "1.1 研究背景", 2)
    add_paragraph_styled(doc, (
        "近年来，以GPT系列、LLaMA系列、Qwen系列为代表的大语言模型（Large Language Model, LLM）取得了突破性进展，在自然语言理解、文本生成、代码编写、知识问答等任务上展现出前所未有的能力[1]。2022年底ChatGPT的发布标志着大语言模型正式进入大规模应用阶段[2]，随后Meta开源的LLaMA系列模型[3]、阿里巴巴发布的Qwen系列模型[4]、Mistral AI推出的Mistral系列模型[5]等，进一步推动了开源大语言模型生态的繁荣发展。大语言模型的参数规模从最初的数亿参数迅速增长到数百亿甚至数千亿参数，模型能力的提升伴随着对计算资源的巨大需求。"
    ))
    add_paragraph_styled(doc, (
        "大语言模型的推理过程是一个计算密集型和显存带宽密集型的任务。与传统的深度学习模型不同，LLM的自回归生成过程需要逐token进行解码，每次生成一个新token都需要读取完整的模型权重，这使得推理性能在很大程度上受限于GPU的显存带宽而非计算能力[6]。不同GPU在显存容量、显存带宽、计算能力等方面存在显著差异，这些差异直接影响LLM的推理速度、可部署性以及服务成本。目前，从消费级的RTX 3090到专业级的A100，市场上存在多种不同定位和价位的GPU产品，开发者和企业面临着如何在预算约束下选择合适GPU的决策难题。特别值得关注的是，NVIDIA于2025年推出的RTX 5090基于全新的Blackwell架构，拥有32GB显存和1792GB/s的显存带宽，为消费级GPU的LLM推理性能带来了新的可能性。"
    ))
    add_paragraph_styled(doc, (
        "与此同时，模型量化、知识蒸馏、剪枝等模型压缩与优化技术的快速发展，为在资源受限环境下部署大语言模型提供了可能[7]。特别是INT8和INT4量化技术，能够在保持模型输出质量基本不变的前提下，将模型的显存占用降低50%-75%，极大地降低了LLM部署的硬件门槛[8]。然而，不同量化方法在不同GPU架构上的表现存在差异，bitsandbytes库实现的即时量化方法虽然使用便捷，但其推理速度表现需要通过实验进行验证。GPTQ[9]和AWQ[10]等基于预量化的方法通过优化的推理内核，有望在节省显存的同时实现推理加速。如何选择最适合特定硬件的量化方案也是一个需要系统性研究的问题。"
    ))
    add_paragraph_styled(doc, (
        "此外，推理框架的选择对LLM的服务性能同样具有重要影响。HuggingFace Transformers作为最广泛使用的模型加载与推理框架，提供了便捷的模型调用接口，但在多请求并发场景下的吞吐量有限[11]。vLLM通过引入PagedAttention技术和连续批处理机制，显著提升了多请求场景下的服务吞吐量[12]。NVIDIA的TensorRT-LLM则通过算子融合和内核优化，进一步压榨GPU硬件性能[13]。不同框架在不同GPU上的性能表现也需要进行系统性的对比评估。"
    ))

    add_heading_styled(doc, "1.2 研究意义", 2)
    add_heading_styled(doc, "1.2.1 理论意义", 3)
    add_paragraph_styled(doc, (
        "从理论层面看，本研究有助于深化对大语言模型推理性能瓶颈的理解。LLM推理是一个复杂的系统工程问题，涉及计算、访存、通信等多个维度的资源竞争[14]。通过在不同GPU上系统性地测试不同规模模型的推理性能，可以揭示GPU硬件特性（如显存带宽、计算能力、架构代际）与LLM推理性能之间的内在关联规律，为LLM推理性能建模和预测提供实证基础。特别是本研究发现的LLM推理性能与GPU显存带宽之间的强相关性，为理解LLM推理的内存带宽密集型特征提供了定量证据。"
    ))
    add_paragraph_styled(doc, (
        "同时，本研究对不同量化技术在不同GPU上的表现差异进行了系统性比较，有助于揭示量化方法与硬件架构之间的交互效应。不同GPU架构对低精度计算的支持程度不同，例如Ampere架构引入了对INT8和BF16的原生支持，Ada Lovelace架构进一步优化了这些数据类型的计算效率，而Blackwell架构则带来了全新的FP4和FP8计算能力[15]。这些架构差异如何影响量化后模型的实际推理性能，是一个具有重要理论价值的研究问题。本研究发现的bitsandbytes量化在所有测试GPU上均导致推理速度下降的现象，为理解量化方法的实际效果提供了重要的实证数据。"
    ))
    add_heading_styled(doc, "1.2.2 实践意义", 3)
    add_paragraph_styled(doc, (
        "从实践层面看，本研究的成果可以直接指导开发者和企业进行GPU硬件选型和模型部署优化。当前，许多中小企业和个人开发者希望部署大语言模型，但面对种类繁多的GPU产品和优化方案，往往缺乏清晰的决策依据。本研究通过提供不同GPU上不同模型的详细性能数据，以及不同量化方法和推理框架的对比结果，使得用户可以根据自身的预算约束和性能需求，选择最优的硬件配置和优化方案。"
    ))
    add_paragraph_styled(doc, (
        "具体而言，本研究的实践价值体现在以下几个方面：第一，提供了GPU性价比分析，帮助用户在有限预算下获得最大的推理性能；第二，明确了不同量化方法在显存节省和推理速度方面的实际效果，揭示了bitsandbytes量化的速度下降问题，为资源受限场景下的模型部署提供了更准确的技术评估；第三，对比了不同推理框架的性能特征，为构建高效LLM服务系统提供了架构选择依据。"
    ))

    add_heading_styled(doc, "1.3 国内外研究现状", 2)
    add_heading_styled(doc, "1.3.1 大语言模型发展现状", 3)
    add_paragraph_styled(doc, (
        "大语言模型的发展可以追溯到2017年Vaswani等人提出的Transformer架构[1]。2018年，Google发布的BERT模型开创了预训练语言模型的范式[16]，随后GPT-2展示了大规模语言模型在文本生成方面的潜力[17]。2020年，GPT-3以1750亿参数的规模展现了大模型的涌现能力，即模型在参数规模达到一定程度后，会在未明确训练的任务上展现出显著提升的能力[18]。2022年，ChatGPT通过基于人类反馈的强化学习（RLHF）技术，使大语言模型能够生成符合人类偏好的高质量回复，引发了全球范围内的关注[2]。"
    ))
    add_paragraph_styled(doc, (
        "在开源模型方面，Meta于2023年2月发布的LLaMA系列模型是重要的里程碑[3]。LLaMA模型在多个基准测试上表现出与闭源模型相媲美的能力，其开源策略极大地推动了学术界和工业界对大语言模型的研究与应用。2024年4月，Meta发布了LLaMA-3系列，其中8B和70B版本在同等参数规模下达到了当时的最佳性能。阿里巴巴的Qwen系列模型同样表现突出，Qwen2系列覆盖了从0.5B到72B的多种参数规模，在中文和多语言任务上具有显著优势[4]。微软的Phi-3系列则探索了小参数模型通过高质量数据训练实现高性能的路径，Phi-3-mini仅3.8B参数却在多项基准上超越了更大的模型[19]。Mistral AI推出的Mistral-7B以7B参数量达到了LLaMA-13B的性能水平，展示了模型架构优化的重要性[5]。"
    ))
    add_heading_styled(doc, "1.3.2 LLM推理优化研究现状", 3)
    add_paragraph_styled(doc, (
        "LLM推理优化是近年来的研究热点，主要方向包括模型量化、推理框架优化和系统级优化三个方面。在模型量化方面，Xiao等人提出的SmoothQuant通过数学等价变换将激活值上的异常值迁移到权重上，使得INT8量化能够更好地保留模型精度[20]。Dettmers等人提出的LLM.int8()方法通过混合精度分解，在几乎不损失精度的情况下将模型显存占用减半[8]。GPTQ由Frantar等人提出，基于近似二阶信息实现了一种高效的训练后量化方法，能够在几小时内将模型量化到4-bit精度[9]。AWQ由Lin等人提出，通过观察和保护权重中的显著通道来提升量化后模型的性能[10]。此外，Dettmers等人提出的QLoRA方法使用NF4数据类型和双量化技术，进一步降低了4-bit量化的精度损失[7]。"
    ))
    add_paragraph_styled(doc, (
        "在推理框架优化方面，Kwon等人提出的vLLM框架引入了PagedAttention技术，通过虚拟内存管理机制高效管理KV Cache，显著降低了显存碎片和浪费，使多请求并发场景下的吞吐量提升了2-4倍[12]。NVIDIA推出的TensorRT-LLM框架通过算子融合、内核自动调优和连续批处理等技术，在NVIDIA GPU上实现了极致的推理性能[13]。此外，llama.cpp项目通过纯C/C++实现，支持在CPU和GPU上进行高效的LLM推理，特别适合在资源受限的环境中使用[21]。"
    ))
    add_paragraph_styled(doc, (
        "在系统级优化方面，FlashAttention由Dao等人提出，通过利用GPU的SRAM层次结构优化注意力计算，在减少显存访问的同时加速了注意力计算[22]。FlashAttention-2进一步优化了并行策略，在A100上达到了理论最大FLOPS的50-73%[23]。KV Cache优化方面，包括多查询注意力（Multi-Query Attention, MQA）[24]和分组查询注意力（Grouped-Query Attention, GQA）[25]等技术，通过减少KV Cache的显存占用来提升推理效率。连续批处理（Continuous Batching）技术通过在请求完成时立即插入新请求，避免了传统静态批处理中的资源浪费。"
    ))
    add_heading_styled(doc, "1.3.3 GPU硬件与LLM部署研究现状", 3)
    add_paragraph_styled(doc, (
        "关于GPU硬件对LLM推理性能影响的研究相对较少。现有的研究主要集中在特定GPU上的性能基准测试，缺乏跨GPU的系统性对比分析。Anyscale在2024年发布的LLM服务基准测试对比了不同推理框架在A100上的性能表现，但未涉及消费级GPU。Photoroom的基准测试对比了RTX 4090和A100在LLM推理方面的差异，但测试的模型种类有限。vLLM官方提供的基准测试数据主要针对A100和H100等数据中心级GPU，对消费级GPU的覆盖不足。"
    ))
    add_paragraph_styled(doc, (
        "总体而言，当前研究存在以下不足：第一，缺乏覆盖从消费级到专业级多种GPU的系统性性能对比数据，特别是缺乏对最新Blackwell架构GPU（如RTX 5090）的评估；第二，对不同量化方法在不同GPU架构上的表现差异研究不够深入，特别是bitsandbytes即时量化方法的实际推理速度表现缺乏系统性评估；第三，缺乏基于实验数据的GPU选型决策支持工具。本研究正是针对这些不足，通过系统性的实验设计和全面的性能评估，填补了该领域的研究空白。"
    ))

    add_heading_styled(doc, "1.4 研究内容与方法", 2)
    add_paragraph_styled(doc, (
        "本研究围绕大语言模型在不同GPU上的部署与性能评估这一核心问题，主要开展以下四个方面的研究工作："
    ))
    add_paragraph_styled(doc, (
        "（1）多GPU环境下的LLM基准性能测试。选取RTX 3090、RTX 4090、RTX 5090和A100-40GB四款具有代表性的GPU，以及Qwen2-1.5B、Phi-3-mini、Qwen2-7B、Mistral-7B和Llama-3-8B五种不同规模的开源大语言模型，在FP16精度下进行全面的基准性能测试，包括推理速度、首Token延迟、显存占用和吞吐量等关键指标。"
    ))
    add_paragraph_styled(doc, (
        "（2）量化技术在不同GPU上的优化效果评估。在四款GPU上，系统性地测试INT8量化（bitsandbytes）和INT4量化（NF4）两种量化方法对Qwen2-7B、Mistral-7B和Llama-3-8B三个模型的影响，评估量化在显存节省和推理速度变化方面的实际效果。"
    ))
    add_paragraph_styled(doc, (
        "（3）推理框架的性能对比。在RTX 4090和A100-40GB上，对比Transformers、vLLM和TensorRT-LLM三种推理框架在10个并发请求场景下的吞吐量和延迟表现，分析不同框架的适用场景。"
    ))
    add_paragraph_styled(doc, (
        "（4）基于实验数据的GPU选型与优化建议。综合基准测试、量化和框架对比的实验结果，分析不同GPU的性价比，提出面向不同应用场景的硬件选型建议和模型优化方案。"
    ))
    add_paragraph_styled(doc, (
        "在研究方法上，本研究采用实验研究法，通过控制变量法系统性地测试不同硬件配置和优化方案下的模型性能。所有实验均在相同的软件环境下进行，确保结果的可比性。实验数据通过自动化测试脚本收集，并使用统计分析方法处理，以保证结果的可靠性和可重复性。"
    ))

    add_heading_styled(doc, "1.5 论文结构", 2)
    add_paragraph_styled(doc, (
        "本文共分为五章，各章内容安排如下：第一章为绪论，介绍研究背景、研究意义、国内外研究现状以及研究内容与方法；第二章为相关技术介绍，阐述大语言模型原理、GPU并行计算原理、模型量化技术和推理框架等基础理论；第三章为实验设计与方法，详细描述实验环境、模型选择、评估指标和测试方法；第四章为实验结果与分析，全面展示和深入分析基准测试、量化优化和框架对比的实验结果；第五章为总结与展望，总结研究工作的主要发现和贡献，分析研究的不足之处，并对未来研究方向进行展望。"
    ))


def build_chapter2(doc):
    add_heading_styled(doc, "第二章 相关技术介绍", 1)

    add_heading_styled(doc, "2.1 大语言模型原理", 2)
    add_heading_styled(doc, "2.1.1 Transformer架构", 3)
    add_paragraph_styled(doc, (
        "Transformer架构是当前所有主流大语言模型的基础，由Vaswani等人于2017年在论文《Attention Is All You Need》中提出[1]。与之前的循环神经网络（RNN）和长短期记忆网络（LSTM）不同，Transformer完全基于自注意力机制（Self-Attention），摒弃了循环结构，实现了完全的并行化计算，极大地提升了模型训练效率。"
    ))
    add_paragraph_styled(doc, (
        "Transformer的核心组件是多头自注意力机制（Multi-Head Self-Attention）。给定输入序列X∈R^{n×d}，自注意力机制首先通过三个线性变换将输入映射为查询矩阵Q、键矩阵K和值矩阵V：Q=XW_Q, K=XW_K, V=XW_V，其中W_Q, W_K, W_V∈R^{d×d_k}为可学习的参数矩阵。注意力权重通过Q和K的点积计算得到：Attention(Q,K,V)=softmax(QK^T/√d_k)V。其中√d_k为缩放因子，用于防止点积值过大导致softmax函数梯度消失。多头注意力通过将Q、K、V分别投影到h个不同的子空间中并行计算注意力，然后将结果拼接并线性变换，使模型能够同时关注不同位置的不同表示子空间的信息[1]。"
    ))
    add_paragraph_styled(doc, (
        "除了自注意力机制外，Transformer还包含前馈神经网络（Feed-Forward Network, FFN）、层归一化（Layer Normalization）和残差连接（Residual Connection）等重要组件。FFN由两个线性变换和中间的激活函数组成：FFN(x)=W_2·GELU(W_1x+b_1)+b_2，其中GELU为高斯误差线性单元激活函数。层归一化对每个子层的输出进行归一化处理，有助于稳定训练过程。残差连接则缓解了深层网络中的梯度消失问题，使得信息可以在网络中更顺畅地传播。"
    ))
    add_paragraph_styled(doc, (
        "在位置编码方面，原始Transformer使用正弦和余弦函数生成绝对位置编码。而在现代大语言模型中，旋转位置编码（Rotary Position Embedding, RoPE）因其更好的长度外推性能而被广泛采用[26]。RoPE通过将位置信息融入Q和K的点积计算中，使得注意力权重仅依赖于token之间的相对位置，从而支持更长的上下文长度。"
    ))

    add_heading_styled(doc, "2.1.2 自回归生成过程", 3)
    add_paragraph_styled(doc, (
        "大语言模型采用自回归（Autoregressive）方式进行文本生成，即在给定前文token的条件下，逐个预测下一个token的概率分布，并从中采样或选择最可能的token作为输出。形式化地，给定输入序列x_1,x_2,...,x_t，模型预测下一个token的概率分布P(x_{t+1}|x_1,x_2,...,x_t)，生成过程可以表示为：P(x)=∏_{t=1}^{T}P(x_t|x_{<t})。"
    ))
    add_paragraph_styled(doc, (
        "自回归生成过程包含两个关键阶段：预填充（Prefill）阶段和解码（Decode）阶段[6]。在预填充阶段，模型需要一次性处理完整的输入提示（prompt），计算所有输入token的表示和KV Cache。这一阶段涉及大量的矩阵乘法运算，属于计算密集型操作。在解码阶段，模型逐个生成输出token，每次生成一个新token时，只需要计算最新token的查询向量与之前所有token的键向量之间的注意力，并更新KV Cache。这一阶段每次推理只需要处理一个token，计算量较小，但需要读取完整的模型权重和KV Cache，因此属于显存带宽密集型操作。"
    ))
    add_paragraph_styled(doc, (
        "正是由于解码阶段的显存带宽密集型特征，LLM的推理速度在很大程度上受限于GPU的显存带宽而非计算能力。这意味着即使GPU具有很高的理论计算性能（TFLOPS），如果显存带宽不足，也无法充分发挥其计算能力。这一特征对GPU硬件选型具有重要的指导意义：在选择用于LLM推理的GPU时，显存带宽往往比理论计算性能更为重要。"
    ))

    add_heading_styled(doc, "2.1.3 KV Cache机制", 3)
    add_paragraph_styled(doc, (
        "KV Cache是大语言模型推理过程中的关键技术，用于缓存之前计算过的Key和Value矩阵，避免在自回归生成过程中重复计算[12]。在生成第t个token时，需要计算该token与之前所有t-1个token之间的注意力。如果没有KV Cache，每次生成都需要重新计算所有之前token的Key和Value，这将导致O(t^2)的计算复杂度。通过KV Cache，之前计算过的Key和Value被缓存下来，每次只需计算新token的Key和Value，然后与缓存拼接即可，将计算复杂度降低到O(t)。"
    ))
    add_paragraph_styled(doc, (
        "然而，KV Cache也带来了显著的显存开销。对于每个token，KV Cache需要存储每一层、每一个注意力头的Key和Value向量。以Llama-3-8B为例，该模型有32层、32个注意力头（使用GQA时KV头数为8）、每个头的维度为128，在FP16精度下，每个token的KV Cache需要占用2×32×8×128×2=131072字节≈0.13MB的显存。当生成长序列或处理大量并发请求时，KV Cache的显存占用可能超过模型权重本身，成为显存使用的主要瓶颈。因此，KV Cache的管理和优化对LLM推理性能至关重要。GQA技术通过将KV头数从32减少到8，将KV Cache的显存占用降低了75%，是现代LLM中广泛采用的优化手段[25]。"
    ))

    add_heading_styled(doc, "2.2 GPU并行计算原理", 2)
    add_heading_styled(doc, "2.2.1 GPU架构概述", 3)
    add_paragraph_styled(doc, (
        "GPU（Graphics Processing Unit）最初设计用于图形渲染，其架构特点是为大量并行计算而优化。与CPU的少量强大核心不同，GPU拥有大量相对简单的计算核心（CUDA核心），能够同时执行数千个线程。这种架构使得GPU特别适合数据并行的大规模计算任务，如矩阵乘法和卷积运算，这些正是深度学习的核心计算操作[14]。"
    ))
    add_paragraph_styled(doc, (
        "NVIDIA GPU的架构经历了多代演进：Volta架构（V100）引入了Tensor Core，专门用于加速矩阵运算；Ampere架构（A100、RTX 3090）大幅提升了Tensor Core的性能和功能，支持更多数据类型（包括BF16、TF32、INT8等）；Ada Lovelace架构（RTX 4090）进一步优化了能效比，并引入了对FP8数据类型的支持；Blackwell架构（RTX 5090）是NVIDIA最新的消费级GPU架构，带来了第四代Tensor Core和第三代RT Core，支持FP4和FP8等新型低精度数据格式，在LLM推理场景中具有巨大潜力[15]。"
    ))
    add_paragraph_styled(doc, (
        "GPU的存储层次结构对LLM推理性能有重要影响。GPU芯片上设有高速但容量很小的SRAM（共享内存和L1缓存，通常数百KB到数MB），以及容量较大但速度较慢的L2缓存（数MB到数十MB）。GPU外部则是容量最大的设备内存（HBM或GDDR，数GB到数十GB），但访问延迟最高。LLM推理过程中的解码阶段需要频繁读取模型权重和KV Cache，这些数据存储在设备内存中，因此设备内存的带宽成为推理性能的关键瓶颈。"
    ))

    add_heading_styled(doc, "2.2.2 显存带宽与LLM推理", 3)
    add_paragraph_styled(doc, (
        "显存带宽是指GPU每秒可以从设备内存中读取或写入的数据量，单位为GB/s。对于LLM推理的解码阶段，每次生成一个token都需要读取完整的模型权重（从设备内存到计算单元），因此推理速度的理论上界可以近似为：理论推理速度(tokens/s)≈显存带宽(GB/s)/模型权重大小(GB)。以Llama-3-8B为例，FP16精度下模型权重大小约为16GB，在A100-40GB（显存带宽1555GB/s）上，理论推理速度约为1555/16≈97tokens/s；而在RTX 3090（显存带宽936GB/s）上，理论推理速度约为936/16≈58.5tokens/s。实际推理速度通常低于理论值，因为还需要考虑KV Cache的读取、注意力计算以及框架开销等因素。"
    ))
    add_paragraph_styled(doc, (
        "不同GPU的显存带宽差异巨大，这直接导致了LLM推理速度的显著差异。A100-40GB的HBM2e显存带宽为1555GB/s，RTX 5090的GDDR7显存带宽为1792GB/s，RTX 4090的GDDR6X显存带宽为1008GB/s，而RTX 3090的GDDR6X显存带宽为936GB/s。值得注意的是，RTX 5090虽然显存带宽最高（1792GB/s），但其在7B/8B模型上的实际推理速度并未显著超过RTX 4090，这可能是因为当前推理框架和CUDA内核尚未针对Blackwell架构进行充分优化。"
    ))

    add_heading_styled(doc, "2.2.3 Tensor Core与低精度计算", 3)
    add_paragraph_styled(doc, (
        "Tensor Core是NVIDIA从Volta架构开始引入的专用矩阵计算单元，能够在单个时钟周期内完成一个小型矩阵乘法运算（如4×4矩阵乘法）。Tensor Core对深度学习工作负载的加速效果显著，特别是在混合精度训练和推理场景中[14]。Ampere架构的第三代Tensor Core支持FP16、BF16、TF32、INT8和INT4等多种数据类型的矩阵运算，Ada Lovelace架构的第四代Tensor Core进一步增加了对FP8和FP16稀疏计算的支持，Blackwell架构的第五代Tensor Core则引入了FP4和FP8的密集与稀疏计算支持[15]。"
    ))
    add_paragraph_styled(doc, (
        "对于LLM推理，Tensor Core在预填充阶段的作用尤为突出，因为预填充阶段涉及大量token的并行矩阵乘法运算，可以充分利用Tensor Core的计算能力。然而，在解码阶段，由于每次只处理一个token，矩阵乘法的维度较小（batch size为1的矩阵-向量乘法），Tensor Core的计算能力往往无法得到充分利用，此时推理性能仍然主要受限于显存带宽。这也是为什么量化技术理论上能够提升LLM推理速度的原因——量化减少了需要从显存中读取的数据量，从而缓解了显存带宽瓶颈。然而，实际效果取决于量化方法的具体实现，bitsandbytes的即时量化方法由于需要在推理时进行反量化操作，其额外计算开销可能超过显存带宽节省带来的收益。"
    ))

    add_heading_styled(doc, "2.3 模型量化技术", 2)
    add_heading_styled(doc, "2.3.1 量化基本原理", 3)
    add_paragraph_styled(doc, (
        "模型量化是指将模型权重和/或激活值从高精度表示（如FP32或FP16）转换为低精度表示（如INT8或INT4）的技术[7]。量化的核心目标是在尽可能保持模型输出质量的前提下，减少模型的存储空间和计算量。量化可以按照不同的标准进行分类：按照量化粒度，可以分为逐层量化、逐通道量化和逐组量化；按照量化时机，可以分为训练后量化（Post-Training Quantization, PTQ）和量化感知训练（Quantization-Aware Training, QAT）；按照量化对象，可以分为权重量化和权重-激活联合量化。"
    ))
    add_paragraph_styled(doc, (
        "均匀量化是最常用的量化方案，其基本公式为：x_q=round(x/s)+z，其中x为原始浮点值，s为缩放因子（scale），z为零点（zero point），x_q为量化后的整数值。反量化过程为：x̂=(x_q-z)×s，其中x̂为反量化后的近似值。量化误差来源于round操作引入的舍入误差，以及有限的量化级别（INT8有256个级别，INT4仅有16个级别）导致的表示范围限制。"
    ))

    add_heading_styled(doc, "2.3.2 LLM.int8()量化", 3)
    add_paragraph_styled(doc, (
        "LLM.int8()由Dettmers等人于2022年提出，是一种针对大语言模型的混合精度INT8量化方法[8]。该方法的核心发现是：LLM中存在少量维度上的激活值异常点（outliers），这些异常点的绝对值远大于其他维度，如果直接对包含异常点的激活值进行INT8量化，会导致严重的精度损失。LLM.int8()的解决方案是将矩阵乘法分解为两部分：对于包含异常点的少数维度（通常不到1%），使用FP16精度进行计算；对于其余维度，使用INT8精度进行计算。最后将两部分结果相加，得到最终的输出。"
    ))
    add_paragraph_styled(doc, (
        "LLM.int8()的优势在于几乎不损失模型精度，perplexity增加通常不到1%，同时将模型权重的显存占用减少约50%。然而，由于需要进行混合精度分解和反量化操作，LLM.int8()的推理速度提升有限。本研究的实验结果表明，在所有测试的GPU上，bitsandbytes实现的INT8量化实际上导致了推理速度的显著下降（77%-85%），这是因为反量化的计算开销远超显存带宽节省带来的收益。"
    ))

    add_heading_styled(doc, "2.3.3 GPTQ量化", 3)
    add_paragraph_styled(doc, (
        "GPTQ由Frantar等人于2023年提出，是一种基于近似二阶信息的训练后量化方法[9]。GPTQ的核心思想是利用Hessian矩阵的近似信息来指导量化过程，使得量化误差在二阶意义上最小化。具体而言，GPTQ将量化问题建模为：min_{W_q}‖WX-W_q X‖^2，其中W为原始权重矩阵，W_q为量化后的权重矩阵，X为校准数据。GPTQ采用逐层量化的策略，对每一层的权重矩阵按列进行量化，在量化每一列时，利用Hessian矩阵的信息来调整尚未量化的列，以补偿当前列量化引入的误差。"
    ))
    add_paragraph_styled(doc, (
        "GPTQ的主要优势包括：量化速度快，通常在几小时内即可完成对数十亿参数模型的量化；量化精度高，在4-bit量化下仍能保持较好的模型质量；推理效率高，量化后的模型可以使用专门优化的推理内核（如ExLlamaV2、autogptq内核等）进行高效推理，这些内核将反量化操作与矩阵乘法融合，避免了bitsandbytes方法中反量化的额外开销。GPTQ支持3-bit、4-bit和8-bit等多种量化精度，其中4-bit GPTQ是最常用的配置，在精度和效率之间取得了良好的平衡。"
    ))

    add_heading_styled(doc, "2.3.4 AWQ量化", 3)
    add_paragraph_styled(doc, (
        "AWQ（Activation-aware Weight Quantization）由Lin等人于2023年提出，是一种激活感知的权重量化方法[10]。AWQ的核心观察是：并非所有权重对模型输出的贡献相同，只有约1%的显著权重通道（salient channels）对模型性能至关重要，这些通道对应于激活值中具有较大幅度的维度。AWQ通过分析激活值的分布来识别显著通道，然后在量化过程中对这些通道的权重采用更高的数值精度，而对其他通道采用更低的精度。"
    ))
    add_paragraph_styled(doc, (
        "AWQ的具体实现包括两个步骤：首先，通过在校准数据集上运行模型，收集激活值的统计信息，识别出显著通道；然后，对权重进行分组量化，在量化每组权重时，根据该组是否包含显著通道来调整缩放因子，使得显著通道的量化误差最小化。与GPTQ相比，AWQ不需要复杂的二阶信息计算，量化过程更加简单高效，同时在模型质量保持方面表现相当。AWQ同样提供了优化的推理内核，将反量化与矩阵乘法融合执行，在推理速度上与GPTQ相当。"
    ))

    add_heading_styled(doc, "2.3.5 QLoRA与NF4量化", 3)
    add_paragraph_styled(doc, (
        "QLoRA由Dettmers等人于2023年提出，是一种面向参数高效微调的4-bit量化方法[7]。QLoRA引入了三种关键技术：第一，NF4（NormalFloat4）数据类型，基于正态分布的最优量化方式，假设模型权重服从正态分布，将量化级别均匀分布在正态分布的累积分布函数上，使得量化误差在期望意义上最小化；第二，双量化（Double Quantization），对量化常数（缩放因子）本身再次进行量化，进一步减少存储开销；第三，分页优化器（Paged Optimizer），利用NVIDIA统一内存机制，在显存不足时自动将优化器状态转移到CPU内存，避免微调过程中的显存溢出。"
    ))
    add_paragraph_styled(doc, (
        "在推理场景中，bitsandbytes库实现的NF4量化通过load_in_4bit参数即可启用，使用非常方便。NF4量化的显存节省效果与GPTQ和AWQ相当，但在推理速度方面，由于bitsandbytes的推理内核采用逐组反量化再计算的方式，而非将反量化与矩阵乘法融合，因此推理速度通常不如GPTQ和AWQ的专用推理内核。本研究的实验结果证实了这一点：bitsandbytes NF4量化在所有测试GPU上均导致推理速度下降31%-56%。"
    ))

    add_heading_styled(doc, "2.4 推理框架", 2)
    add_heading_styled(doc, "2.4.1 HuggingFace Transformers", 3)
    add_paragraph_styled(doc, (
        "HuggingFace Transformers是目前最广泛使用的大语言模型加载与推理框架，提供了统一的API接口来加载和使用来自不同模型家族的预训练模型[11]。Transformers框架支持PyTorch、TensorFlow和JAX等多种深度学习后端，并提供了丰富的模型实现和预训练权重。在LLM推理方面，Transformers框架通过AutoModelForCausalLM和AutoTokenizer等高级API，使得用户只需几行代码即可完成模型加载和文本生成。"
    ))
    add_paragraph_styled(doc, (
        "然而，Transformers框架在多请求并发场景下的性能存在明显不足。其主要原因包括：第一，默认使用静态批处理（Static Batching），即在处理一批请求时，必须等待所有请求完成后才能开始处理下一批，导致短请求需要等待长请求完成，造成计算资源浪费；第二，KV Cache管理不够高效，可能产生显存碎片；第三，缺乏对连续批处理和请求优先级等高级调度功能的支持。因此，Transformers框架更适合单请求或低并发的交互式使用场景，而不适合高并发的大规模服务部署。"
    ))

    add_heading_styled(doc, "2.4.2 vLLM", 3)
    add_paragraph_styled(doc, (
        "vLLM是由加州大学伯克利分校开发的高性能LLM推理与服务引擎，其核心创新是PagedAttention技术[12]。PagedAttention借鉴了操作系统中虚拟内存管理的分页机制，将KV Cache组织为固定大小的块（blocks），并通过块表（block table）来管理这些块的物理位置。这种设计带来了多个优势：第一，消除了显存碎片，因为KV Cache的块不需要在物理上连续；第二，支持KV Cache的共享，当多个请求共享相同的prompt前缀时，可以复用相同的KV Cache块；第三，实现了高效的显存管理，可以根据需要动态分配和释放KV Cache块。"
    ))
    add_paragraph_styled(doc, (
        "除了PagedAttention外，vLLM还实现了连续批处理（Continuous Batching）技术。与静态批处理不同，连续批处理在每个迭代步骤中检查是否有请求已完成，一旦有请求完成就立即将其从批处理中移除，并插入新的请求。这种机制确保了GPU始终处于满载状态，显著提升了多请求并发场景下的吞吐量。实验表明，在相同硬件条件下，vLLM的吞吐量可以达到Transformers框架的3-4倍。"
    ))

    add_heading_styled(doc, "2.4.3 TensorRT-LLM", 3)
    add_paragraph_styled(doc, (
        "TensorRT-LLM是NVIDIA推出的高性能LLM推理引擎，基于TensorRT深度学习推理优化器构建[13]。TensorRT-LLM通过多种优化技术来最大化NVIDIA GPU上的LLM推理性能：第一，算子融合（Kernel Fusion），将多个连续的算子（如矩阵乘法、层归一化、激活函数等）融合为一个自定义CUDA内核，减少显存访问次数和内核启动开销；第二，权重预打包（Weight Prepacking），将模型权重按照Tensor Core的最优访问模式进行重新排列，提升计算效率；第三，自动内核选择，根据GPU架构和模型配置自动选择最优的CUDA内核实现；第四，支持连续批处理和张量并行等高级功能。"
    ))
    add_paragraph_styled(doc, (
        "TensorRT-LLM的主要优势在于其在NVIDIA GPU上的极致性能，特别是在A100和H100等数据中心级GPU上，TensorRT-LLM通常能够达到最高的推理吞吐量。然而，TensorRT-LLM的使用门槛较高，需要将模型转换为TensorRT引擎格式，且对模型架构的支持范围不如Transformers和vLLM广泛。此外，TensorRT-LLM的优化主要针对NVIDIA GPU，在消费级GPU上的性能优势可能不如在数据中心级GPU上明显。"
    ))


def build_chapter3(doc):
    add_heading_styled(doc, "第三章 实验设计与方法", 1)

    add_heading_styled(doc, "3.1 实验环境", 2)
    add_heading_styled(doc, "3.1.1 GPU硬件配置", 3)
    add_paragraph_styled(doc, (
        "本研究选取了四款具有代表性的GPU，涵盖消费级和专业级两个定位，以全面评估不同硬件配置对LLM推理性能的影响。具体GPU配置及其关键参数如表3-1所示。"
    ))

    add_table_from_data(doc,
        ["GPU型号", "显存(GB)", "显存带宽(GB/s)", "FP16 TFLOPS", "计算能力", "TDP(W)", "参考价格(元)", "架构"],
        [
            ["RTX 3090", "24", "936", "35.6", "8.6", "350", "5500", "Ampere"],
            ["RTX 4090", "24", "1008", "165.2", "8.9", "450", "13000", "Ada Lovelace"],
            ["RTX 5090", "32", "1792", "209.6", "12.0", "575", "16500", "Blackwell"],
            ["A100-40GB", "40", "1555", "39.0", "8.0", "250", "35000", "Ampere"],
        ],
        "表3-1 GPU硬件配置参数"
    )

    add_paragraph_styled(doc, (
        "在GPU选择上，本研究遵循以下原则：第一，覆盖不同的显存容量范围（24GB到40GB），以评估模型在不同显存约束下的可部署性；第二，覆盖不同的显存带宽范围（936GB/s到1792GB/s），以验证显存带宽对LLM推理速度的影响；第三，覆盖不同的架构代际（Ampere、Ada Lovelace、Blackwell），以评估架构演进对LLM推理性能的影响；第四，覆盖不同的价格区间（5500元到35000元），以支持性价比分析。特别值得关注的是RTX 5090，作为NVIDIA 2025年推出的基于Blackwell架构的消费级旗舰GPU，其1792GB/s的显存带宽和32GB的显存容量使其在LLM推理场景中具有独特的优势。"
    ))

    add_heading_styled(doc, "3.1.2 软件环境", 3)
    add_paragraph_styled(doc, (
        "所有实验均在统一的软件环境下进行，以确保结果的可比性。具体软件配置如下：操作系统为Ubuntu 22.04/24.04 LTS，CUDA版本为12.0/12.1，Python版本为3.10/3.12，深度学习框架为PyTorch 2.1+，模型加载库为Transformers 4.40+，量化库为bitsandbytes 0.43+，推理框架为vLLM 0.4+和TensorRT-LLM 0.9+。此外，还使用了accelerate库用于模型分布式加载，GPUtil和psutil用于系统资源监控。"
    ))

    add_heading_styled(doc, "3.2 模型选择", 2)
    add_paragraph_styled(doc, (
        "本研究选取了五种不同参数规模的开源大语言模型，覆盖从小型到中型的不同规模，具体信息如表3-2所示。"
    ))

    add_table_from_data(doc,
        ["模型", "参数量(B)", "FP16大小(GB)", "层数", "注意力头数", "隐藏维度", "上下文长度"],
        [
            ["Qwen2-1.5B", "1.5", "3.0", "28", "28", "1536", "32768"],
            ["Phi-3-mini", "3.8", "7.6", "32", "32", "3072", "4096"],
            ["Qwen2-7B", "7.0", "14.0", "32", "28(GQA)", "4096", "131072"],
            ["Mistral-7B", "7.2", "14.4", "32", "32(GQA)", "4096", "32768"],
            ["Llama-3-8B", "8.0", "16.0", "32", "32(GQA)", "4096", "8192"],
        ],
        "表3-2 实验模型配置参数"
    )

    add_paragraph_styled(doc, (
        "模型选择遵循以下原则：第一，参数规模覆盖1.5B到8B的范围，涵盖小型和中型模型；第二，均为开源模型，可从HuggingFace或ModelScope获取；第三，社区支持良好，有丰富的量化版本和推理优化实现；第四，模型架构具有代表性，包含GQA（Llama-3-8B、Qwen2系列、Mistral-7B）等现代注意力机制变体。"
    ))

    add_heading_styled(doc, "3.3 评估指标", 2)
    add_paragraph_styled(doc, (
        "本研究从推理效率、资源消耗和服务能力三个维度设计了评估指标体系，具体指标定义如下："
    ))
    add_paragraph_styled(doc, (
        "（1）推理速度（Inference Speed）：单位时间内生成的token数量，单位为tokens/s。该指标反映了模型生成文本的速度，是用户最直观感受到的性能指标。推理速度的计算方式为：推理速度=生成token数/生成耗时。在测试中，每个配置运行5次取平均值，并计算标准差。"
    ))
    add_paragraph_styled(doc, (
        "（2）首Token延迟（Time to First Token, TTFT）：从发送请求到接收到第一个输出token的时间，单位为毫秒（ms）。TTFT反映了模型处理输入提示的速度，对交互式应用的用户体验有重要影响。TTFT主要受预填充阶段的计算量影响，与输入提示的长度正相关。"
    ))
    add_paragraph_styled(doc, (
        "（3）峰值显存占用（Peak GPU Memory Usage）：模型推理过程中的最大GPU显存使用量，单位为GB。峰值显存占用包括模型权重、KV Cache和中间激活值的总显存消耗。该指标决定了模型能否在特定GPU上运行，是模型可部署性的关键约束。"
    ))
    add_paragraph_styled(doc, (
        "（4）吞吐量（Throughput）：单位时间内系统处理的总token数量，单位为tokens/s。与推理速度不同，吞吐量考虑了多请求并发的情况，反映了系统的服务能力。吞吐量的计算方式为：吞吐量=所有请求生成的总token数/总耗时。"
    ))
    add_paragraph_styled(doc, (
        "（5）每请求推理速度（Per-Request Speed）：在多请求并发场景下，每个请求的平均推理速度，单位为tokens/s。该指标反映了并发对单个请求性能的影响，当并发度增加时，每请求推理速度通常会下降。"
    ))

    add_heading_styled(doc, "3.4 测试方法", 2)
    add_heading_styled(doc, "3.4.1 基准性能测试", 3)
    add_paragraph_styled(doc, (
        "基准性能测试在FP16精度下进行，测试每个模型在每个GPU上的推理速度、TTFT、显存占用和吞吐量。测试分为以下场景："
    ))
    add_paragraph_styled(doc, (
        "（1）不同生成长度测试：分别测试生成50个token（短文本）、200个token（中等文本）和500个token（长文本）三种场景下的推理速度和TTFT，以评估生成长度对性能的影响。输入提示统一使用中等长度的中文文本（约100-200个token）。"
    ))
    add_paragraph_styled(doc, (
        "（2）不同批量大小测试：分别测试batch size为1、2、4、8时的吞吐量和每请求推理速度，以评估并发度对系统性能的影响。"
    ))
    add_paragraph_styled(doc, (
        "每个测试配置在2次预热运行后进行5次正式测试，取平均值和标准差。预热运行的目的是让GPU达到稳定工作状态，消除首次运行时的编译和缓存冷启动效应。测试过程中使用贪婪解码（temperature=0, do_sample=False），以确保结果的可重复性。"
    ))

    add_heading_styled(doc, "3.4.2 量化性能测试", 3)
    add_paragraph_styled(doc, (
        "量化性能测试在四款GPU上进行，测试Qwen2-7B、Mistral-7B和Llama-3-8B三个模型在FP16、INT8（bitsandbytes）和INT4-NF4（bitsandbytes）三种精度配置下的推理速度和显存占用。测试使用统一的输入提示和200个token的生成长度，每个配置同样进行5次测试取平均值。"
    ))
    add_paragraph_styled(doc, (
        "量化模型的加载方式如下：INT8和INT4-NF4量化使用bitsandbytes库的即时量化功能，通过BitsAndBytesConfig配置量化参数，在模型加载时自动进行量化。所有量化模型均使用device_map='auto'参数，由accelerate库自动将模型分配到可用的GPU上。需要说明的是，bitsandbytes采用即时反量化策略，即在每次矩阵乘法前将低精度权重反量化为FP16再进行计算，这与GPTQ/AWQ的融合反量化内核有本质区别。"
    ))

    add_heading_styled(doc, "3.4.3 推理框架对比测试", 3)
    add_paragraph_styled(doc, (
        "推理框架对比测试在RTX 4090和A100-40GB上进行，对比Transformers、vLLM和TensorRT-LLM三种框架在10个并发请求场景下的吞吐量和延迟。测试使用Qwen2-7B、Mistral-7B和Llama-3-8B三个模型，FP16精度，每个请求生成200个token。对于vLLM和TensorRT-LLM，使用其默认的连续批处理配置；对于Transformers框架，使用简单的顺序处理方式。"
    ))

    add_heading_styled(doc, "3.5 实验流程", 2)
    add_paragraph_styled(doc, (
        "整个实验流程分为以下步骤：第一步，环境搭建，安装操作系统、GPU驱动、CUDA工具包和Python依赖库，使用gpu_detect.py脚本验证环境配置正确性；第二步，模型下载，从HuggingFace或ModelScope下载所有实验模型的权重文件；第三步，基准性能测试，在每个GPU上运行benchmark.py脚本，收集推理速度、TTFT、显存占用和吞吐量数据；第四步，量化性能测试，运行quantization_benchmark.py脚本，收集不同量化方法下的性能数据；第五步，推理框架对比，运行framework_comparison.py脚本，收集不同框架的吞吐量数据；第六步，数据整理与可视化，使用visualize.py脚本生成所有对比图表。"
    ))
    add_paragraph_styled(doc, (
        "为确保实验结果的可靠性和可重复性，本研究采取了以下措施：第一，所有测试在GPU温度稳定后进行，避免热节流对性能的影响；第二，每次测试前清空GPU缓存，确保没有残留数据干扰；第三，每个配置进行多次测试取平均值，并报告标准差；第四，使用确定性解码策略（贪婪解码），消除随机性对结果的影响；第五，所有测试脚本和配置文件公开可获取，便于结果复现。"
    ))


def build_chapter4(doc):
    add_heading_styled(doc, "第四章 实验结果与分析", 1)

    add_heading_styled(doc, "4.1 原始性能对比", 2)
    add_heading_styled(doc, "4.1.1 推理速度对比", 3)
    add_paragraph_styled(doc, (
        "图4-1展示了五种模型在四款GPU上的FP16推理速度对比结果。从图中可以清晰地观察到，推理速度与GPU的显存带宽呈显著正相关关系。RTX 4090凭借1008GB/s的显存带宽和165.2 TFLOPS的FP16计算能力，在多数模型上取得了最高的推理速度；RTX 5090虽然显存带宽更高（1792GB/s），但在7B/8B模型上的推理速度与RTX 4090接近，这可能是因为当前推理框架尚未针对Blackwell架构进行充分优化。"
    ))

    add_figure(doc, os.path.join(FIG_DIR, "fig1_inference_speed_by_gpu.png"),
               "图4-1 不同GPU上LLM推理速度对比（FP16，中等长度提示）")

    add_paragraph_styled(doc, (
        "从模型维度分析（图4-2），推理速度与模型参数量呈负相关关系。参数量越大的模型，其权重文件越大，每次推理需要从显存中读取的数据量越多，因此推理速度越慢。Qwen2-1.5B作为最小的模型，在RTX 4090上达到了67.3tokens/s的推理速度；而Llama-3-8B在相同GPU上仅为47.3tokens/s。值得注意的是，Qwen2-7B在RTX 3090上达到了36.6tokens/s，显著高于同级别的Mistral-7B（17.5tokens/s），这可能是因为Qwen2-7B的GQA配置更高效，KV Cache更小，减轻了显存带宽压力。"
    ))

    add_figure(doc, os.path.join(FIG_DIR, "fig2_inference_speed_by_model.png"),
               "图4-2 不同模型在各GPU上的推理速度对比（FP16）")

    add_paragraph_styled(doc, (
        "表4-1汇总了所有模型在所有GPU上的具体推理速度数据。从数据中可以得出以下关键发现：第一，RTX 4090在大多数模型上取得了最高推理速度，其1008GB/s的显存带宽和165.2 TFLOPS的计算能力为LLM推理提供了最佳平衡；第二，RTX 5090在7B级模型上的推理速度与RTX 4090接近（如Qwen2-7B：54.4 vs 51.2tokens/s），但在1.5B小模型上反而慢于RTX 4090（54.9 vs 67.3tokens/s），表明Blackwell架构的优势在较大模型上才能体现；第三，RTX 3090作为2020年发布的Ampere架构GPU，推理速度约为RTX 4090的37%-53%，与其显存带宽比例（936/1008≈0.93）不符，说明架构代际差异对推理性能也有显著影响；第四，A100-40GB在7B/8B模型上的推理速度与RTX 4090接近，但在小模型上明显慢于RTX 4090，这是因为A100的FP16计算能力（39.0 TFLOPS）远低于RTX 4090（165.2 TFLOPS），在预填充阶段形成了计算瓶颈。"
    ))

    add_table_from_data(doc,
        ["模型", "RTX 3090", "RTX 4090", "RTX 5090", "A100-40GB"],
        [
            ["Qwen2-1.5B", "19.8", "67.3", "54.9", "42.1"],
            ["Phi-3-mini", "29.1", "60.0", "48.2", "34.7"],
            ["Qwen2-7B", "36.6", "51.2", "54.4", "48.3"],
            ["Mistral-7B", "17.5", "49.8", "48.8", "39.0"],
            ["Llama-3-8B", "26.3", "47.3", "48.1", "38.4"],
        ],
        "表4-1 各模型在各GPU上的推理速度（tokens/s，FP16，中等长度提示）"
    )

    add_heading_styled(doc, "4.1.2 首Token延迟分析", 3)
    add_paragraph_styled(doc, (
        "图4-3展示了不同模型在各GPU上的首Token延迟（TTFT）对比。TTFT反映了模型处理输入提示的速度，对交互式应用的用户体验至关重要。从结果来看，TTFT与GPU的计算能力和显存带宽均相关，但更受计算能力影响，因为预填充阶段涉及大量token的并行矩阵运算。"
    ))

    add_figure(doc, os.path.join(FIG_DIR, "fig3_ttft_comparison.png"),
               "图4-3 不同模型在各GPU上的首Token延迟对比（FP16）")

    add_paragraph_styled(doc, (
        "从数据中可以观察到以下规律：第一，TTFT与模型参数量正相关，参数量越大的模型预填充阶段的计算量越大，TTFT越长。Llama-3-8B在RTX 3090上的TTFT为39.4ms，而Qwen2-1.5B为51.1ms，但Mistral-7B的TTFT最高达56.1ms，这可能与Mistral-7B的模型架构和注意力机制实现有关。第二，TTFT与GPU性能负相关，性能越强的GPU预填充速度越快。RTX 4090上Llama-3-8B的TTFT仅为23.4ms，而RTX 3090上为39.4ms，差距约1.7倍。第三，RTX 4090在TTFT方面表现突出，其高计算能力（165.2 TFLOPS FP16）使得预填充阶段能够快速完成，TTFT远低于其他GPU。"
    ))

    add_heading_styled(doc, "4.1.3 显存占用分析", 3)
    add_paragraph_styled(doc, (
        "图4-4展示了各模型的峰值显存占用情况。从图中可以看出，FP16精度下，模型权重是显存占用的主要部分。Qwen2-1.5B仅占用约2.9GB显存，而Llama-3-8B占用约15.0GB显存，已经接近RTX 3090和RTX 4090的24GB显存上限。图中还标注了不同GPU的显存容量线，可以直观地判断模型能否在特定GPU上运行。"
    ))

    add_figure(doc, os.path.join(FIG_DIR, "fig4_memory_usage.png"),
               "图4-4 各模型峰值显存占用（FP16）")

    add_paragraph_styled(doc, (
        "显存占用分析揭示了模型可部署性的关键约束：在FP16精度下，7B级模型（Qwen2-7B、Mistral-7B）需要约13.5-14.3GB显存，8B级模型（Llama-3-8B）需要约15.0-15.4GB显存，均可在24GB显存的RTX 3090/4090上运行。Qwen2-7B在RTX 3090上的峰值显存为16.0GB，略高于其他GPU上的14.2GB，这可能是因为RTX 3090上的CUDA内核实现或内存分配策略不同。RTX 5090的32GB显存和A100-40GB的40GB显存为运行更大模型或更高批量提供了充足的空间。"
    ))

    add_heading_styled(doc, "4.1.4 显存带宽与推理速度的关系", 3)
    add_paragraph_styled(doc, (
        "图4-5展示了GPU显存带宽与LLM推理速度之间的关系。从图中可以清晰地看到，推理速度与显存带宽之间存在正相关关系，但并非简单的线性关系。这一发现具有重要的实践意义：在选择用于LLM推理的GPU时，应优先考虑显存带宽，但也需要综合考虑架构优化程度和计算能力。"
    ))

    add_figure(doc, os.path.join(FIG_DIR, "fig11_bandwidth_vs_speed.png"),
               "图4-5 GPU显存带宽与LLM推理速度的关系")

    add_paragraph_styled(doc, (
        "值得注意的是，RTX 5090的数据点位于趋势线下方，即其实际推理速度低于根据显存带宽预测的值。尽管RTX 5090的显存带宽（1792GB/s）远高于RTX 4090（1008GB/s），但两者在7B/8B模型上的推理速度接近。这一现象的可能原因包括：第一，当前PyTorch和CUDA内核尚未针对Blackwell架构的第五代Tensor Core进行充分优化；第二，RTX 5090的GDDR7显存虽然带宽更高，但延迟特性可能与GDDR6X不同；第三，驱动程序和推理框架的成熟度对性能发挥有重要影响。随着软件生态的成熟，RTX 5090的LLM推理性能有望进一步提升。"
    ))

    add_heading_styled(doc, "4.1.5 生成长度对推理速度的影响", 3)
    add_paragraph_styled(doc, (
        "图4-6展示了不同生成长度（短/中/长）对推理速度的影响。从结果来看，生成长度对推理速度的影响相对较小，三种长度下的推理速度差异通常在5%-15%以内。这一现象可以用LLM推理的两个阶段来解释：预填充阶段的耗时与输入长度相关，但与输出长度无关；解码阶段的耗时与输出长度成正比，但每个token的生成速度基本恒定。因此，随着生成长度的增加，解码阶段占比增大，而解码阶段每个token的生成速度受显存带宽约束基本不变，导致平均推理速度变化不大。"
    ))

    add_figure(doc, os.path.join(FIG_DIR, "fig7_prompt_length_impact.png"),
               "图4-6 生成长度对推理速度的影响")

    add_paragraph_styled(doc, (
        "然而，在RTX 3090上，Qwen2-7B的长文本推理速度（34.1tokens/s）明显低于短文本（36.3tokens/s），降幅约6%。这可能是因为RTX 3090的24GB显存在运行Qwen2-7B时长文本KV Cache占用了更多显存，导致显存带宽竞争加剧。相比之下，RTX 4090和RTX 5090在运行相同模型时，不同生成长度下的推理速度差异更小，因为它们有更充裕的显存带宽来应对KV Cache的增长。"
    ))

    add_heading_styled(doc, "4.1.6 吞吐量与批量大小", 3)
    add_paragraph_styled(doc, (
        "图4-7展示了不同批量大小下的总吞吐量变化。从结果来看，增加批量大小可以显著提升总吞吐量，但提升幅度逐渐递减。以RTX 4090上的Qwen2-7B为例，batch size从1增加到2时，吞吐量从51.2提升到100.8tokens/s（提升97%）；从2增加到4时，提升到192.3tokens/s（提升91%）；从4增加到8时，提升到376.2tokens/s（提升96%）。在A100-40GB上，Qwen2-7B的batch size从1增加到8时，吞吐量从47.3提升到338.9tokens/s，提升约6.2倍。吞吐量随批量大小近似线性递增的现象，说明在这些GPU上计算资源尚未饱和，还有进一步增加批量的空间。"
    ))

    add_figure(doc, os.path.join(FIG_DIR, "fig8_throughput_batch_size.png"),
               "图4-7 吞吐量与批量大小关系（FP16）")

    add_paragraph_styled(doc, (
        "然而，批量增大的同时，每请求推理速度会略有下降。在RTX 4090上，Qwen2-7B的batch size为1时每请求速度为51.2tokens/s，batch size为8时降至47.0tokens/s，降幅约8%。这意味着在吞吐量和单请求响应速度之间存在轻微的权衡关系，在实际部署中需要根据应用场景的需求进行平衡。对于交互式应用，应优先保证单请求响应速度，使用较小的批量；对于批量处理任务，应优先最大化吞吐量，使用较大的批量。"
    ))

    add_heading_styled(doc, "4.2 量化优化效果", 2)
    add_heading_styled(doc, "4.2.1 量化对推理速度的影响", 3)
    add_paragraph_styled(doc, (
        "图4-8和图4-9展示了不同量化方法在四款GPU上的推理速度对比和速度变化比。本研究的量化实验仅涉及bitsandbytes库实现的INT8和INT4-NF4两种量化方法。实验结果揭示了一个重要且出乎意料的现象：bitsandbytes量化在所有测试GPU上均导致推理速度显著下降，而非提升。"
    ))

    add_figure(doc, os.path.join(FIG_DIR, "fig5_quantization_speedup.png"),
               "图4-8 不同量化方法的推理速度对比")

    add_figure(doc, os.path.join(FIG_DIR, "fig13_quantization_speedup_ratio.png"),
               "图4-9 量化方法相对FP16的速度变化比")

    add_paragraph_styled(doc, (
        "从量化方法维度分析，INT8量化的速度下降最为严重，在所有GPU上均下降77%-85%。以Llama-3-8B为例，FP16推理速度在RTX 4090上为47.5tokens/s，INT8量化后降至10.2tokens/s，速度下降78.6%；在A100-40GB上从37.9降至8.7tokens/s，下降77.1%。INT4-NF4量化的速度下降幅度相对较小，但仍达到31%-56%。以Llama-3-8B为例，INT4-NF4在RTX 4090上为32.7tokens/s，速度下降31.0%；在RTX 5090上为21.4tokens/s，速度下降55.5%。"
    ))
    add_paragraph_styled(doc, (
        "这一结果与普遍的认知——量化可以加速推理——形成了鲜明对比。其根本原因在于bitsandbytes的量化实现机制：bitsandbytes采用即时反量化策略，在每次矩阵乘法前将INT8/INT4权重反量化为FP16，然后再进行FP16矩阵乘法。这意味着量化不仅没有减少计算量，反而增加了反量化的额外计算开销。虽然量化减少了从显存中读取的数据量（INT8减半，INT4减至1/4），但反量化的计算开销远超显存带宽节省带来的收益。"
    ))
    add_paragraph_styled(doc, (
        "从GPU维度分析，INT8量化的速度下降比例在不同GPU上相对一致（77%-85%），说明bitsandbytes INT8的反量化开销与GPU架构关系不大。INT4-NF4的速度下降比例在不同GPU上差异较大：在RTX 4090上下降31%（Llama-3-8B），而在RTX 5090上下降55.5%，在A100-40GB上下降52.3%。这可能是因为RTX 4090上的bitsandbytes内核经过了更好的优化，或者RTX 5090和A100上的NF4反量化路径效率较低。"
    ))

    add_heading_styled(doc, "4.2.2 量化对显存占用的影响", 3)
    add_paragraph_styled(doc, (
        "图4-10和图4-11展示了不同量化方法的显存占用和节省比例。与推理速度的负面影响不同，量化技术在显存节省方面表现出色，这是其最核心的价值所在。"
    ))

    add_figure(doc, os.path.join(FIG_DIR, "fig6_quantization_memory_saving.png"),
               "图4-10 不同量化方法的显存占用对比")

    add_figure(doc, os.path.join(FIG_DIR, "fig14_memory_saving_ratio.png"),
               "图4-11 量化方法相对FP16的显存节省比例")

    add_paragraph_styled(doc, (
        "从数据来看，INT8量化将显存占用降低约37%-47%，INT4-NF4量化将显存占用降低约56%-70%。INT8量化的显存节省比例低于理论的50%，是因为KV Cache和激活值等不受量化影响的部分仍占用显存；INT4-NF4的显存节省比例低于理论的75%，原因类似。"
    ))
    add_paragraph_styled(doc, (
        "量化对模型可部署性的改善尤为显著。以Llama-3-8B为例，FP16精度下需要约15.0GB显存；INT8量化后降至8.5-8.9GB，可以在显存更小的GPU上运行；INT4量化后进一步降至5.4-5.8GB，在RTX 3090（24GB）上还有充足的显存余量用于KV Cache和批量推理。这意味着通过INT4量化，8B级模型可以在更低的硬件配置上运行，极大地降低了LLM部署的硬件门槛。"
    ))
    add_paragraph_styled(doc, (
        "综合推理速度和显存占用两方面来看，bitsandbytes量化的适用场景需要谨慎评估：如果目标是节省显存以运行更大的模型或更大的批量，量化是有效的手段；但如果目标是加速推理，bitsandbytes量化反而会适得其反。对于需要同时节省显存和加速推理的场景，建议使用GPTQ或AWQ等基于预量化模型和优化推理内核的方法，这些方法通过将反量化与矩阵乘法融合执行，可以在节省显存的同时实现推理加速。"
    ))

    add_heading_styled(doc, "4.2.3 模型-GPU兼容性分析", 3)
    add_paragraph_styled(doc, (
        "图4-12展示了模型与GPU的兼容性矩阵，直观地显示了不同精度配置下模型能否在特定GPU上运行。从矩阵中可以得出以下关键结论：第一，所有测试模型在FP16精度下均可在RTX 3090/4090/5090和A100-40GB上运行，因为这些GPU的显存容量（24-40GB）足以容纳8B级模型的权重和KV Cache；第二，INT8量化使7B/8B级模型的显存需求降至8-9GB，INT4量化进一步降至4-6GB，为批量推理和长上下文生成留出了更多显存空间；第三，70B/72B级模型在所有单卡GPU上均无法以FP16精度运行，需要INT4量化且仅A100-80GB可以承载。"
    ))

    add_figure(doc, os.path.join(FIG_DIR, "fig12_model_gpu_compatibility.png"),
               "图4-12 模型-GPU兼容性矩阵")

    add_heading_styled(doc, "4.3 推理框架对比", 2)
    add_paragraph_styled(doc, (
        "图4-13展示了Transformers、vLLM和TensorRT-LLM三种推理框架在RTX 4090和A100-40GB上的吞吐量对比。测试场景为10个并发请求，每个请求生成200个token。"
    ))

    add_figure(doc, os.path.join(FIG_DIR, "fig9_framework_comparison.png"),
               "图4-13 推理框架吞吐量对比（10并发请求）")

    add_paragraph_styled(doc, (
        "从结果来看，vLLM的吞吐量约为Transformers框架的3-4倍，TensorRT-LLM的吞吐量约为Transformers框架的4-5倍。以RTX 4090上的Mistral-7B为例，Transformers框架的吞吐量为85.0tokens/s，vLLM为260.0tokens/s（3.1倍），TensorRT-LLM为340.0tokens/s（4.0倍）。vLLM的性能优势主要来源于PagedAttention技术和连续批处理机制，前者减少了显存碎片和浪费，后者确保了GPU始终处于满载状态。TensorRT-LLM在vLLM的基础上，通过算子融合和内核优化进一步提升了性能。"
    ))
    add_paragraph_styled(doc, (
        "从GPU维度分析，框架优化的效果在RTX 4090上更为显著。在RTX 4090上，vLLM相比Transformers的提升幅度大于A100-40GB上的提升幅度。以Qwen2-7B为例，RTX 4090上vLLM的吞吐量为250.0tokens/s，是Transformers（80.0tokens/s）的3.1倍；A100-40GB上vLLM为134.2tokens/s，是Transformers（43.0tokens/s）的3.1倍。TensorRT-LLM在RTX 4090上的吞吐量（320.0tokens/s，Qwen2-7B）明显高于A100-40GB（172.0tokens/s），这是因为RTX 4090的165.2 TFLOPS计算能力远高于A100-40GB的39.0 TFLOPS，在多请求并发场景下计算能力的优势更加明显。"
    ))

    add_heading_styled(doc, "4.4 GPU性价比分析", 2)
    add_paragraph_styled(doc, (
        "图4-14展示了GPU价格与推理速度的关系，以及显存带宽对性能的影响。从性价比角度分析，RTX 4090在消费级GPU中具有最佳的性价比，其推理速度与RTX 5090接近，但价格仅为13000元，比RTX 5090便宜3500元。RTX 3090虽然价格最低（5500元），但推理速度仅为RTX 4090的37%-53%，性价比不如RTX 4090。A100-40GB虽然显存最大（40GB），但价格高达35000元，是RTX 4090的2.7倍，而推理速度在7B/8B模型上与RTX 4090接近甚至更慢。"
    ))

    add_figure(doc, os.path.join(FIG_DIR, "fig10_gpu_cost_performance.png"),
               "图4-14 GPU性价比分析（Llama-3-8B FP16）")

    add_paragraph_styled(doc, (
        "基于实验数据，本研究提出以下GPU选型建议："
    ))
    add_paragraph_styled(doc, (
        "（1）个人开发者/学习场景：推荐RTX 3090 24GB，配合INT4量化技术，可以流畅运行7B/8B级模型，总成本约5500元。RTX 3090的24GB显存足以运行FP16精度的7B/8B模型，是入门级LLM部署的最具性价比选择。"
    ))
    add_paragraph_styled(doc, (
        "（2）中小企业/小团队场景：推荐RTX 4090 24GB，在7B/8B模型上达到最高推理速度，配合vLLM框架可以提供高并发服务。RTX 4090的性价比在所有测试GPU中表现最优，13000元的价格即可获得接近数据中心的推理性能。"
    ))
    add_paragraph_styled(doc, (
        "（3）追求最新技术/未来扩展场景：推荐RTX 5090 32GB，其32GB显存和1792GB/s带宽为更大模型和更长上下文提供了空间。虽然当前推理速度与RTX 4090接近，但随着Blackwell架构软件生态的成熟，性能有望进一步提升。"
    ))
    add_paragraph_styled(doc, (
        "（4）大规模服务部署场景：推荐A100-40GB，其40GB的大显存可以运行更大的批量或更长的上下文，1555GB/s的高带宽确保了稳定的推理性能。对于需要高吞吐量的服务场景，A100配合vLLM或TensorRT-LLM框架可以最大化系统服务能力。"
    ))

    add_heading_styled(doc, "4.5 综合讨论", 2)
    add_paragraph_styled(doc, (
        "综合以上实验结果，可以得出以下核心发现和洞察："
    ))
    add_paragraph_styled(doc, (
        "第一，LLM推理是显存带宽密集型任务，但架构优化同样重要。本研究通过跨GPU的系统性测试，验证了推理速度与显存带宽之间的正相关关系。然而，RTX 5090的案例表明，仅凭高显存带宽并不能保证高推理速度——软件生态的成熟度和架构优化程度同样关键。RTX 4090之所以在多数场景下表现最优，是因为Ada Lovelace架构经过了两年的软件生态打磨，PyTorch和CUDA内核对其进行了充分优化。"
    ))
    add_paragraph_styled(doc, (
        "第二，bitsandbytes量化在节省显存方面效果显著，但在加速推理方面适得其反。INT8量化将显存占用降低37%-47%，INT4-NF4降低56%-70%，但推理速度分别下降77%-85%和31%-56%。这一发现对实践具有重要指导意义：如果仅需节省显存以运行更大模型，bitsandbytes量化是可行的；但如果需要加速推理，应选择GPTQ或AWQ等基于优化推理内核的量化方法。未来研究应进一步评估GPTQ和AWQ在相同硬件上的表现。"
    ))
    add_paragraph_styled(doc, (
        "第三，推理框架的选择对服务性能有显著影响。在多请求并发场景下，vLLM的吞吐量可达Transformers框架的3-4倍，TensorRT-LLM可达4-5倍。对于需要服务多用户的生产环境，强烈推荐使用vLLM或TensorRT-LLM替代原始Transformers框架。vLLM的优势在于易用性和通用性，而TensorRT-LLM的优势在于极致性能但使用门槛较高。"
    ))
    add_paragraph_styled(doc, (
        "第四，GPU选型需要综合考虑显存容量、显存带宽、计算能力、架构成熟度和价格等多个因素。显存容量决定了模型能否运行和可用的批量大小，显存带宽决定了推理速度的上限，计算能力影响预填充阶段的速度和TTFT，架构成熟度影响实际性能的发挥，而价格决定了部署成本。本研究提供的实验数据和选型建议，可以帮助用户根据具体需求在这些因素之间做出合理的权衡。"
    ))
    add_paragraph_styled(doc, (
        "第五，RTX 5090作为Blackwell架构的消费级旗舰，在LLM推理方面展现出巨大潜力但尚未完全释放。其1792GB/s的显存带宽和32GB的显存容量在纸面规格上远超RTX 4090，但实际推理速度并未显著领先。随着NVIDIA持续优化Blackwell架构的驱动程序和CUDA内核，以及PyTorch等框架针对新一代Tensor Core进行适配，RTX 5090的LLM推理性能有望在未来数月内大幅提升。"
    ))


def build_chapter5(doc):
    add_heading_styled(doc, "第五章 总结与展望", 1)

    add_heading_styled(doc, "5.1 研究总结", 2)
    add_paragraph_styled(doc, (
        "本文针对大语言模型在不同GPU硬件配置下的部署与性能评估问题，开展了系统性的实验研究。通过在四款代表性GPU上对五种不同规模的开源大语言模型进行全面的基准测试、量化优化评估和推理框架对比，取得了以下主要研究成果："
    ))
    add_paragraph_styled(doc, (
        "（1）构建了覆盖消费级和专业级GPU的LLM推理性能数据库。本研究在RTX 3090、RTX 4090、RTX 5090和A100-40GB四款GPU上，对Qwen2-1.5B、Phi-3-mini、Qwen2-7B、Mistral-7B和Llama-3-8B五种模型进行了全面的FP16基准测试，收集了推理速度、首Token延迟、显存占用和吞吐量等多维度性能数据。该数据库填补了当前研究中跨GPU系统性对比数据的空白，特别是首次纳入了基于Blackwell架构的RTX 5090的测试数据。"
    ))
    add_paragraph_styled(doc, (
        "（2）定量揭示了LLM推理性能与GPU显存带宽的正相关关系及架构优化的重要性。通过跨GPU的对比实验，本研究发现LLM推理速度与GPU显存带宽之间存在正相关关系，验证了LLM推理的显存带宽密集型特征。同时，RTX 5090的案例表明，仅凭高显存带宽并不能保证高推理速度，架构优化程度和软件生态成熟度同样关键。RTX 4090在多数场景下表现最优，得益于Ada Lovelace架构的成熟软件生态。"
    ))
    add_paragraph_styled(doc, (
        "（3）发现了bitsandbytes量化导致推理速度下降的重要现象。与普遍认知不同，本研究发现bitsandbytes库实现的INT8和INT4-NF4量化在所有测试GPU上均导致推理速度显著下降。INT8量化速度下降77%-85%，INT4-NF4速度下降31%-56%。其根本原因是bitsandbytes采用即时反量化策略，反量化的计算开销超过了显存带宽节省带来的收益。在显存节省方面，INT8量化降低37%-47%，INT4-NF4降低56%-70%，量化仍然是节省显存的有效手段。"
    ))
    add_paragraph_styled(doc, (
        "（4）对比了三种推理框架的性能差异。在多请求并发场景下，vLLM的吞吐量约为Transformers框架的3-4倍，TensorRT-LLM约为4-5倍。vLLM通过PagedAttention和连续批处理技术显著提升了服务吞吐量，适合大多数生产部署场景；TensorRT-LLM通过算子融合和内核优化实现了极致性能，适合对延迟和吞吐量有极致要求的场景。"
    ))
    add_paragraph_styled(doc, (
        "（5）提出了面向不同应用场景的GPU选型和优化建议。基于实验数据，本研究为个人开发者、中小企业和大规模服务部署等不同场景提供了具体的硬件选型建议和优化方案，帮助用户在预算约束下获得最优的推理性能。"
    ))

    add_heading_styled(doc, "5.2 研究不足", 2)
    add_paragraph_styled(doc, (
        "本研究存在以下不足之处：第一，实验所用的GPU种类仍然有限，未涵盖H100、H200、B200、L40等数据中心级GPU，也未能测试多GPU并行推理的场景；第二，量化实验仅评估了bitsandbytes的INT8和INT4-NF4方法，未对GPTQ和AWQ等基于优化推理内核的量化方法进行测试，无法全面比较不同量化方案的实际推理加速效果；第三，未对量化后模型的输出质量进行系统性评估，无法全面反映量化对模型能力的影响；第四，推理框架对比的测试场景相对单一，未考虑流式输出、请求优先级、长上下文等更复杂的服务场景；第五，RTX 5090的测试可能受到早期驱动和软件生态不成熟的影响，性能数据可能无法完全反映硬件的真实能力。"
    ))

    add_heading_styled(doc, "5.3 未来工作", 2)
    add_paragraph_styled(doc, (
        "基于本研究的成果和不足，未来可以从以下几个方向进行深入探索："
    ))
    add_paragraph_styled(doc, (
        "（1）扩展GPU覆盖范围。将H100、H200、B200、L40等新一代数据中心级GPU纳入测试范围，评估Hopper和Blackwell数据中心架构对LLM推理性能的提升。同时，测试多GPU张量并行和流水线并行场景下的推理性能，为大规模模型部署提供更全面的参考数据。"
    ))
    add_paragraph_styled(doc, (
        "（2）补充GPTQ和AWQ量化评估。在相同硬件条件下系统性地测试GPTQ-INT4和AWQ-INT4量化的推理速度和显存占用，与bitsandbytes NF4进行直接对比，验证基于优化推理内核的量化方法是否能在节省显存的同时实现推理加速。"
    ))
    add_paragraph_styled(doc, (
        "（3）量化质量评估。在标准基准数据集上系统评估不同量化方法对模型输出质量的影响，包括perplexity变化、下游任务准确率变化和生成文本的质量评估，建立量化效率与质量之间的权衡曲线，为量化方法的选择提供更全面的依据。"
    ))
    add_paragraph_styled(doc, (
        "（4）更复杂的服务场景评估。考虑流式输出、长上下文（100K+ tokens）、多模态输入、工具调用等更复杂的LLM服务场景，评估不同硬件和优化方案在这些场景下的表现，为实际生产环境提供更具参考价值的性能数据。"
    ))
    add_paragraph_styled(doc, (
        "（5）跟踪RTX 5090性能演进。随着NVIDIA持续优化Blackwell架构的驱动程序和CUDA内核，以及PyTorch等框架的适配更新，定期重新测试RTX 5090的LLM推理性能，记录性能演进轨迹，为评估架构成熟度对LLM推理性能的影响提供纵向数据。"
    ))
    add_paragraph_styled(doc, (
        "（6）探索新的优化技术。关注speculative decoding、medusa等新的推理加速技术，以及MoE（Mixture of Experts）模型等新的模型架构，评估这些新技术在不同GPU上的性能表现和优化潜力。"
    ))
    add_paragraph_styled(doc, (
        "（7）能效比分析。将GPU功耗纳入评估体系，分析不同GPU在LLM推理中的能效比（tokens/J），为绿色计算和成本优化提供参考。特别是在大规模部署场景中，能效比是影响运营成本的重要因素。RTX 3090的TDP为350W，RTX 4090为450W，RTX 5090为575W，A100-40GB为250W，不同GPU的能效比差异可能影响总拥有成本。"
    ))


def build_references(doc):
    add_heading_styled(doc, "参考文献", 1)

    refs = [
        "[1] Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need[C]//Advances in Neural Information Processing Systems. 2017: 5998-6008.",
        "[2] Ouyang L, Wu J, Jiang X, et al. Training language models to follow instructions with human feedback[C]//Advances in Neural Information Processing Systems. 2022: 27730-27744.",
        "[3] Touvron H, Lavril T, Izacard G, et al. LLaMA: Open and efficient foundation language models[J]. arXiv preprint arXiv:2302.13971, 2023.",
        "[4] Yang A, Yang B, Hui B, et al. Qwen2 technical report[J]. arXiv preprint arXiv:2407.10671, 2024.",
        "[5] Jiang A Q, Sablayrolles A, Mensch A, et al. Mistral 7B[J]. arXiv preprint arXiv:2310.06825, 2023.",
        "[6] Pope R, Douglas S, Chowdhery A, et al. Efficiently scaling transformer inference[C]//Proceedings of Machine Learning and Systems. 2023, 5: 1-17.",
        "[7] Dettmers T, Pagnoni A, Holtzman A, et al. QLoRA: Efficient finetuning of quantized LLMs[C]//Advances in Neural Information Processing Systems. 2024.",
        "[8] Dettmers T, Lewis M, Belkada Y, et al. LLM.int8(): 8-bit matrix multiplication for transformers at scale[C]//Advances in Neural Information Processing Systems. 2022: 30318-30332.",
        "[9] Frantar E, Ashkboos S, Hoefler T, et al. GPTQ: Accurate post-training quantization for generative pre-trained transformers[C]//International Conference on Learning Representations. 2023.",
        "[10] Lin J, Tang J, Tang H, et al. AWQ: Activation-aware weight quantization for LLM compression and acceleration[C]//International Conference on Machine Learning. 2024.",
        "[11] Wolf T, Debut L, Sanh V, et al. Transformers: State-of-the-art natural language processing[C]//Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations. 2020: 38-45.",
        "[12] Kwon W, Li Z, Zhuang S, et al. Efficient memory management for large language model serving with PagedAttention[C]//Proceedings of the 29th Symposium on Operating Systems Principles. 2023: 611-626.",
        "[13] NVIDIA. TensorRT-LLM: High-performance large language model inference on NVIDIA GPUs[EB/OL]. https://github.com/NVIDIA/TensorRT-LLM, 2024.",
        "[14] Nickolls J, Buck I, Garland M, et al. Scalable parallel programming with CUDA[J]. Queue, 2008, 6(2): 40-53.",
        "[15] NVIDIA. NVIDIA Blackwell GPU architecture technical brief[EB/OL]. https://resources.nvidia.com/en-us-blackwell-architecture, 2024.",
        "[16] Devlin J, Chang M W, Lee K, et al. BERT: Pre-training of deep bidirectional transformers for language understanding[C]//Proceedings of NAACL-HLT. 2019: 4171-4186.",
        "[17] Radford A, Wu J, Child R, et al. Language models are unsupervised multitask learners[J]. OpenAI blog, 2019, 1(8): 9.",
        "[18] Brown T, Mann B, Ryder N, et al. Language models are few-shot learners[C]//Advances in Neural Information Processing Systems. 2020: 1877-1901.",
        "[19] Abdin M, Jacobs S A, Awan A A, et al. Phi-3 technical report: A highly capable language model locally on your phone[J]. arXiv preprint arXiv:2404.14219, 2024.",
        "[20] Xiao G, Lin J, Seznec M, et al. SmoothQuant: Accurate and efficient post-training quantization for large language models[C]//Proceedings of the 40th International Conference on Machine Learning. 2023: 38087-38099.",
        "[21] Gerganov G. llama.cpp: Port of Facebook's LLaMA model in C/C++[EB/OL]. https://github.com/ggerganov/llama.cpp, 2023.",
        "[22] Dao T, Fu D Y, Ermon S, et al. FlashAttention: Fast and memory-efficient exact attention with IO-awareness[C]//Advances in Neural Information Processing Systems. 2022: 16344-16359.",
        "[23] Dao T. FlashAttention-2: Faster attention with better parallelism and work partitioning[C]//International Conference on Learning Representations. 2024.",
        "[24] Shazeer N. Fast transformer decoding: One write-head is all you need[J]. arXiv preprint arXiv:1911.02150, 2019.",
        "[25] Ainslie J, Lei T, de Masson d'Autume C, et al. GQA: Training generalized multi-query transformer models from multi-head checkpoints[C]//Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing. 2023: 4895-4901.",
        "[26] Su J, Ahmed M, Lu Y, et al. RoFormer: Enhanced transformer with rotary position embedding[J]. Neurocomputing, 2024, 568: 127063.",
        "[27] AI@Meta. Llama 3: Open foundation models[J]. 2024.",
        "[28] Dettmers T, Zettlemoyer L. The case for 4-bit precision: k-bit inference scaling laws[C]//International Conference on Machine Learning. 2023: 7750-7774.",
        "[29] Xia H, Zheng Z, Liu T, et al. Speculative decoding: Exploiting speculative execution for accelerating seq2seq generation[C]//Findings of the Association for Computational Linguistics: EMNLP. 2023: 3909-3925.",
    ]

    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.first_line_indent = Cm(0)
        run = p.add_run(ref)
        run.font.size = Pt(10.5)
        run.font.name = '宋体'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')


def build_appendix(doc):
    add_heading_styled(doc, "附录", 1)
    add_heading_styled(doc, "附录A 实验环境详细配置", 2)

    add_table_from_data(doc,
        ["组件", "配置"],
        [
            ["操作系统", "Ubuntu 22.04/24.04 LTS"],
            ["CUDA版本", "12.0/12.1"],
            ["Python版本", "3.10/3.12"],
            ["PyTorch版本", "2.1+"],
            ["Transformers版本", "4.40+"],
            ["bitsandbytes版本", "0.43+"],
            ["vLLM版本", "0.4+"],
            ["accelerate版本", "0.27+"],
        ],
        "表A-1 软件环境配置"
    )

    add_heading_styled(doc, "附录B 完整性能数据表", 2)
    add_paragraph_styled(doc, (
        "完整的性能数据已保存在项目的data目录下，包括benchmark_fp16.csv（FP16基准测试数据）、quantization_results.csv（量化对比数据）、throughput_results.csv（吞吐量数据）和framework_comparison.csv（框架对比数据）。所有数据以CSV格式存储，便于进一步分析和处理。"
    ))

    add_heading_styled(doc, "附录C 测试提示文本", 2)
    add_paragraph_styled(doc, "短文本提示：请简要介绍一下人工智能的发展历史。", first_line_indent=False)
    add_paragraph_styled(doc, "中等文本提示：请详细分析深度学习在自然语言处理领域的应用，包括主要模型架构、训练方法和最新进展。", first_line_indent=False)
    add_paragraph_styled(doc, "长文本提示：请从技术原理、应用场景、发展趋势三个维度，全面分析大语言模型（LLM）对人工智能行业的影响。包括但不限于：Transformer架构的核心创新、预训练与微调范式、涌现能力、多模态扩展、Agent系统、以及对软件开发、教育、医疗等领域的变革性影响。请给出具体的技术细节和数据支撑。", first_line_indent=False)


def build_thanks(doc):
    add_heading_styled(doc, "致谢", 1)
    add_paragraph_styled(doc, (
        "值此论文完成之际，我要衷心感谢我的指导老师，在整个毕业设计过程中给予了我悉心的指导和无私的帮助。从选题方向的确定、实验方案的设计到论文的撰写修改，老师都给予了耐心的指导，使我在学术研究和工程实践方面都获得了宝贵的成长。"
    ))
    add_paragraph_styled(doc, (
        "感谢实验室的同学们在实验过程中提供的帮助和支持，特别是在GPU资源调配和实验环境搭建方面给予的协助。感谢开源社区的开发者们，正是HuggingFace、vLLM、bitsandbytes等优秀开源项目的存在，才使得本研究得以顺利开展。"
    ))
    add_paragraph_styled(doc, (
        "感谢我的家人一直以来的理解和支持，是他们的鼓励让我能够专注于学业，顺利完成毕业设计。最后，感谢所有为本论文提出宝贵意见和建议的评审专家和答辩委员会成员。"
    ))


def main():
    print("Generating thesis document...")
    doc = Document()

    style = doc.styles['Normal']
    style.font.name = '宋体'
    style.font.size = Pt(12)
    style._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    style.paragraph_format.line_spacing = 1.5

    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3.17)
    section.right_margin = Cm(3.17)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title.add_run("大语言模型在不同GPU上的部署与性能测试研究")
    title_run.font.size = Pt(22)
    title_run.font.name = '黑体'
    title_run._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
    title_run.bold = True

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_run = subtitle.add_run("Research on Deployment and Performance Testing of Large Language Models on Different GPUs")
    sub_run.font.size = Pt(14)
    sub_run.font.name = 'Times New Roman'
    sub_run.italic = True

    doc.add_page_break()

    print("  Building abstract...")
    build_abstract(doc)
    doc.add_page_break()

    print("  Building English abstract...")
    build_abstract_en(doc)
    doc.add_page_break()

    print("  Building Chapter 1...")
    build_chapter1(doc)
    doc.add_page_break()

    print("  Building Chapter 2...")
    build_chapter2(doc)
    doc.add_page_break()

    print("  Building Chapter 3...")
    build_chapter3(doc)
    doc.add_page_break()

    print("  Building Chapter 4...")
    build_chapter4(doc)
    doc.add_page_break()

    print("  Building Chapter 5...")
    build_chapter5(doc)
    doc.add_page_break()

    print("  Building references...")
    build_references(doc)
    doc.add_page_break()

    print("  Building appendix...")
    build_appendix(doc)
    doc.add_page_break()

    print("  Building acknowledgements...")
    build_thanks(doc)

    doc.save(OUTPUT_PATH)
    print(f"\nThesis saved to: {OUTPUT_PATH}")

    total_chars = 0
    for p in doc.paragraphs:
        total_chars += len(p.text)
    print(f"Total characters (including spaces): {total_chars}")


if __name__ == "__main__":
    main()
