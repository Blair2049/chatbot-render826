import os
from lightrag import LightRAG, QueryParam
import json
import time
import numpy as np

from lightrag.utils import EmbeddingFunc
from lightrag.llm import openai_complete_if_cache, openai_embedding
import asyncio
import logging
import random

#########
# Uncomment the below two lines if running in a jupyter notebook to handle the async nature of rag.insert()
# import nest_asyncio
# nest_asyncio.apply()
#########
from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()

#Create working directory
WORKING_DIR = "/Users/yanglilan/Desktop/LIGHTRAGESG/LightRAG-version-5.1.0/LightRAG/us"
if not os.path.exists(WORKING_DIR):
    os.mkdir(WORKING_DIR)


# Define llm & embedding llm
async def llm_model_func(
    prompt, system_prompt=None, history_messages=[], keyword_extraction=False, **kwargs
) -> str:
    return await openai_complete_if_cache(
        "gpt-4o-mini",
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        api_key=os.getenv("OPENAI_API_KEY"),
        **kwargs
    )

async def embedding_func(texts: list[str]) -> np.ndarray:
    return await openai_embedding(
        texts,
        model="text-embedding-ada-002",
        api_key=os.getenv("OPENAI_API_KEY")
    )

# function test
async def test_funcs():
    result = await llm_model_func("How are you?")
    print("llm_model_func: ", result)

    result = await embedding_func(["How are you?"])
    print("embedding_func: ", result)


asyncio.run(test_funcs())

# Apply LightRAG

async def main():
    try:

        rag = LightRAG(
            working_dir=WORKING_DIR,
            llm_model_func=llm_model_func,  # gpt_4o_mini_complete (from lightrag.llm import gpt_4o_mini_complete)
            embedding_func=EmbeddingFunc(
                embedding_dim=1536, # 4096
                max_token_size=8192,
                func=embedding_func,
            ),
            addon_params={
                "insert_batch_size": 4
            }
        )

        input_directory = "/Users/yanglilan/Desktop/LIGHTRAGESG/LightRAG-version-5.1.0/LightRAG/woods"
        file_list = [os.path.join(input_directory, file) for file in os.listdir(input_directory)]

        import chardet

        documents = []
        for file_path in file_list:
            with open(file_path, "rb") as f:
                raw = f.read()
                encoding = chardet.detect(raw)['encoding']
            try:
                documents.append(raw.decode(encoding))
            except Exception as e:
                print(f"Failed to decode {file_path} with encoding {encoding}: {e}")

        # documents = []
        # for file_path in file_list:
        #     with open(file_path, "r", encoding="utf-8") as f:
        #         documents.append(f.read())

        await rag.ainsert(documents, split_by_character="\n#")

        # with open("LightRAG/book.txt", "r", encoding="utf-8") as f:
        #     await rag.ainsert(f.read(), split_by_character="\n#")

        # Perform hybrid search
        # 运行 10 次查询

        query = (f"""
            Identify the importance of 'Water' in the California High Speed Rail Project.  
            - Definition -  
            Water, in the context of the California High Speed Rail Project, refers to the strategic management, protection, and sustainable use of water resources, including groundwater, surface water, and aquatic ecosystems, to ensure environmental compliance, minimize ecological impacts, and support stakeholder trust. It encompasses comprehensive strategies to monitor water quality, manage runoff, protect watercourses, and mitigate flood risks across the project’s extensive construction and operational phases. By integrating advanced technologies, stakeholder collaboration, and regulatory adherence, HS2 aims to safeguard water resources, preserve biodiversity, and align with the UK’s environmental and sustainability goals, while addressing the concerns of communities, environmental groups, and regulators throughout the project’s lifecycle.  

            - Key Characteristics -  
            Water Quality Monitoring: Deployment of real-time sensors and testing protocols to track water quality parameters, such as pH, turbidity, and contaminants, in nearby rivers and aquifers.  
            Runoff Management: Implementation of sustainable drainage systems (SuDS) to control construction-related runoff and prevent pollution of watercourses.  
            Flood Risk Mitigation: Designing infrastructure with flood-resilient features, such as culverts and retention basins, to manage extreme weather events and protect communities.  
            Groundwater Protection: Employing techniques like impermeable barriers and dewatering controls to safeguard aquifers from contamination or depletion during tunneling and excavation.  
            Aquatic Ecosystem Preservation: Relocating or restoring habitats, such as wetlands or streams, to minimize disruption to aquatic biodiversity and comply with ecological standards.  
            Stakeholder Engagement: Collaborating with local communities, environmental NGOs, and water authorities to address water-related concerns and build trust.  
            Regulatory Compliance: Adhering to UK water management regulations, including the Water Framework Directive and Environment Agency standards, to meet legal obligations.  
            Water Efficiency Practices: Utilizing water-saving technologies and recycling systems during construction to reduce freshwater consumption and environmental impact.  
            Pollution Prevention: Implementing spill containment, silt traps, and waste management protocols to prevent contaminants from entering water bodies.  
            Hydrological Modeling: Using advanced simulations to predict water flow changes and assess impacts on local hydrology, informing project design and mitigation.  
            Community Water Benefits: Supporting local water initiatives, such as improved drainage or community water projects, to enhance public goodwill and project legacy.  
            Climate Resilience Integration: Incorporating climate change projections into water management plans to ensure long-term sustainability of water resources.  
            Transparent Reporting: Regularly publishing water monitoring data and mitigation outcomes to maintain accountability with regulators and the public.  
            Innovative Water Technologies: Adopting cutting-edge solutions, such as smart water monitoring or bioengineered filtration, to enhance water management efficiency.  
            Cross-Project Coordination: Collaborating with other infrastructure projects or regional water boards to manage cumulative impacts on shared water resources.  
            Water Management Metrics: Establishment of measurable indicators, such as water quality compliance rates, flood risk reduction percentages, biodiversity restoration success, or stakeholder satisfaction, to evaluate and enhance water management efforts.  
            """
                 )

        # 执行查询
        response = await rag.aquery(
            query,
            param=QueryParam(mode="mix", threshold=0.83)
        )
        print(response)


    except Exception as e:
        print(f"An error occurred: {e}")


if __name__ == "__main__":
    asyncio.run(main())


# Perform naive search
# print(rag.query("What are the top themes in this story?", param=QueryParam(mode="naive")))

# Perform local search
# print(rag.query("What are the top themes in this story?", param=QueryParam(mode="local")))
#
# # Perform global search
# print(rag.query("What are the top themes in this story?", param=QueryParam(mode="global")))

# Perform mix search (Knowledge Graph + Vector Retrieval)
# Mix mode combines knowledge graph and vector search:
# - Uses both structured (KG) and unstructured (vector) information
# - Provides comprehensive answers by analyzing relationships and context
# - Supports image content through HTML img tags
# - Allows control over retrieval depth via top_k parameter

