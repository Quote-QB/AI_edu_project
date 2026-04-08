# AI_edu_project

## Bert 文件夹

### bert_emb
- 功能：层级化专业语义向量生成  
- 输入数据：  
  - `majors_hierarchy.xlsx`（专业层级结构、专业名称、简介、培养目标、培养方案文本）  
- 输出结果：  
  - `level1_embs.h5`（一级专业语义中心向量）  
  - `level2_embs.h5`（二级分流专业语义中心向量）  
  - `level3_embs.h5`（三级学科语义中心向量）  
- 说明：基于BERT生成固定维度专业嵌入，构建三级专业语义知识库  

### check_data
- 功能：专业嵌入文件校验与结构查看  
- 输入数据：  
  - `level1_embs.h5`  
  - `level2_embs.h5`  
  - `level3_embs.h5`  
- 输出结果：数据维度+前十行

### user_item_emb
- 功能：用户课程行为序列嵌入生成  
- 输入数据：  
  - `course_item_embs.h5`
  - `user_item_interact":"user_item_interact.h5`  
- 输出结果：  
  - `user_item_emb.h5`
- 说明：将用户课程序列编码为固定维度向量，用于专业匹配  

### Aggregation
- 功能：学生行为序列到层级专业空间的映射与Top-K聚合  
- 输入数据：  
  - `level1_embs.h5`、`level2_embs.h5`、`level3_embs.h5`  
  - `user_item_emb.h5`  
- 输出结果：  
  - `user_level1_top5.h5`  
  - `user_level2_top5.h5`  
  - `user_level3_top5.h5`  
- 说明：计算课程嵌入与各层级专业嵌入的余弦相似度，输出每个学生在三级专业体系下的Top5专业向量  
<img width="415" height="696" alt="image" src="https://github.com/user-attachments/assets/6f8fadde-04da-4736-8c96-f4a7319d1e2a" />
