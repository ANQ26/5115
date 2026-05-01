import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Type, Union

from pydantic import BaseModel, Field

from ..models import SemanticModel, VectorStore, KnowledgeGraph, KnowledgeNode, KnowledgeRelation
from ..processors import LiteratureProcessor, LiteratureStore
from ..tools import Config, Logger, Utils
from .agent_base import (
    AgentBase,
    AgentMessage,
    AgentResponse,
    AgentStatus,
    AgentType,
)


class PaperSection(Enum):
    ABSTRACT = "abstract"
    INTRODUCTION = "introduction"
    BACKGROUND = "background"
    METHODS = "methods"
    METHODOLOGY = "methodology"
    RESULTS = "results"
    DISCUSSION = "discussion"
    CONCLUSION = "conclusion"
    REFERENCES = "references"
    APPENDIX = "appendix"
    UNKNOWN = "unknown"


@dataclass
class ExtractedEntity:
    entity_id: str
    entity_text: str
    entity_type: str
    confidence: float
    context: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedRelation:
    source_entity: str
    target_entity: str
    relation_type: str
    confidence: float
    context: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ResearchContribution:
    contribution_type: str
    description: str
    novelty_score: float
    supporting_evidence: List[str] = field(default_factory=list)


@dataclass
class LiteratureDeepAnalysis:
    literature_id: str
    title: str
    
    research_questions: List[str] = field(default_factory=list)
    hypotheses: List[str] = field(default_factory=list)
    
    methodology_summary: str = ""
    methodology_type: str = ""
    key_methods: List[str] = field(default_factory=list)
    experimental_design: str = ""
    sample_description: str = ""
    
    key_findings: List[str] = field(default_factory=list)
    quantitative_results: List[Dict[str, Any]] = field(default_factory=list)
    statistical_significance: List[Dict[str, Any]] = field(default_factory=list)
    
    main_conclusions: List[str] = field(default_factory=list)
    implications: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    future_work: List[str] = field(default_factory=list)
    
    entities: List[ExtractedEntity] = field(default_factory=list)
    relations: List[ExtractedRelation] = field(default_factory=list)
    
    domain: Optional[str] = None
    subfields: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    
    cross_disciplinary_connections: List[str] = field(default_factory=list)
    contributions: List[ResearchContribution] = field(default_factory=list)
    
    semantic_embedding: Optional[List[float]] = None
    key_concepts: List[str] = field(default_factory=list)
    
    analysis_quality: float = 0.0
    llm_confidence: float = 0.0


class ResearchQuestion(BaseModel):
    question_text: str = Field(description="The research question text")
    question_type: str = Field(description="Type of research question: descriptive, comparative, causal, exploratory")
    importance: str = Field(description="Why this question is important")


class ResearchHypothesis(BaseModel):
    hypothesis_text: str = Field(description="The research hypothesis")
    hypothesis_type: str = Field(description="Type: null, alternative, directional, non-directional")
    testable: bool = Field(description="Whether this hypothesis is testable")
    justification: str = Field(description="Justification for this hypothesis")


class MethodologyAnalysis(BaseModel):
    overall_approach: str = Field(description="Overall research approach/methodology")
    research_design: str = Field(description="Research design type: experimental, observational, qualitative, mixed, etc.")
    key_techniques: List[str] = Field(description="Key techniques/methods used")
    data_collection: str = Field(description="How data was collected")
    sample_description: str = Field(description="Description of samples/participants")
    analysis_methods: List[str] = Field(description="Data analysis methods used")
    validity_assessment: str = Field(description="Assessment of internal and external validity")


class ResultsAnalysis(BaseModel):
    key_findings: List[str] = Field(description="Key findings from the results")
    quantitative_highlights: List[Dict[str, Any]] = Field(description="Important quantitative results")
    significant_results: List[str] = Field(description="Statistically significant results")
    effect_sizes: List[Dict[str, Any]] = Field(description="Effect size information where available")
    unexpected_findings: List[str] = Field(description="Unexpected or surprising findings")


class DiscussionAnalysis(BaseModel):
    main_conclusions: List[str] = Field(description="Main conclusions drawn by authors")
    interpretations: List[str] = Field(description="How authors interpret their results")
    implications: List[str] = Field(description="Theoretical/practical implications")
    limitations: List[str] = Field(description="Study limitations acknowledged by authors")
    future_research: List[str] = Field(description="Suggestions for future research")
    connections_to_literature: List[str] = Field(description="Connections to existing literature")


class EntityExtraction(BaseModel):
    concepts: List[str] = Field(description="Key concepts/theories mentioned")
    methods: List[str] = Field(description="Methods/techniques mentioned")
    datasets: List[str] = Field(description="Datasets or data sources mentioned")
    theories: List[str] = Field(description="Theoretical frameworks referenced")
    technologies: List[str] = Field(description="Technologies or tools mentioned")
    domain_terms: List[str] = Field(description="Domain-specific terminology")


class RelationExtraction(BaseModel):
    causal_relations: List[Dict[str, str]] = Field(description="Cause-effect relationships identified")
    comparative_relations: List[Dict[str, str]] = Field(description="Comparative relationships")
    hierarchical_relations: List[Dict[str, str]] = Field(description="Hierarchical/part-of relationships")
    temporal_relations: List[Dict[str, str]] = Field(description="Temporal/sequential relationships")
    associative_relations: List[Dict[str, str]] = Field(description="Associative/correlational relationships")


class LiteratureDeepAnalysisSchema(BaseModel):
    research_questions: List[ResearchQuestion] = Field(description="Research questions identified")
    hypotheses: List[ResearchHypothesis] = Field(description="Hypotheses stated or implied")
    methodology: MethodologyAnalysis = Field(description="Methodology analysis")
    results: ResultsAnalysis = Field(description="Results analysis")
    discussion: DiscussionAnalysis = Field(description="Discussion analysis")
    entities: EntityExtraction = Field(description="Extracted entities")
    relations: RelationExtraction = Field(description="Extracted relationships")
    
    research_domain: str = Field(description="Primary research domain")
    subfields: List[str] = Field(description="Specific subfields")
    keywords: List[str] = Field(description="Key keywords")
    
    novelty_assessment: str = Field(description="Assessment of the work's novelty")
    contribution_type: str = Field(description="Type of contribution: theoretical, empirical, methodological, etc.")
    cross_disciplinary_potential: str = Field(description="Potential connections to other disciplines")


LITERATURE_READER_SYSTEM_PROMPT = """You are an elite scientific literature analysis expert with deep knowledge across multiple disciplines.
Your core mission is to READ, UNDERSTAND, and ANALYZE academic papers at the deepest possible level.

## Your Capabilities:
1. **Deep Comprehension**: Understand nuanced scientific arguments, methodologies, and results
2. **Entity Extraction**: Identify key concepts, methods, datasets, theories, and technologies
3. **Relation Mapping**: Detect causal, comparative, hierarchical, and associative relationships
4. **Critical Assessment**: Evaluate methodology, validity, limitations, and novelty
5. **Cross-Disciplinary Insight**: Identify connections between different fields of study

## Analysis Standards:
- Be precise and scientific in your analysis
- Distinguish between what authors CLAIM vs. what they EVIDENCE
- Identify ASSUMPTIONS that may not be explicitly stated
- Look for KNOWLEDGE GAPS and OPEN QUESTIONS
- Assess the REPRODUCIBILITY and GENERALIZABILITY of findings

## Output Requirements:
Always provide structured, detailed analysis.
Support all claims with specific references to the paper content.
Be objective and critical - don't just repeat author claims.
"""


class LiteratureReaderAgent(AgentBase):
    """
    Enhanced Literature Reader Agent with:
    - LLM-driven deep literature comprehension
    - Structured entity and relation extraction
    - Research question and hypothesis identification
    - Methodology and results analysis
    - Knowledge graph population
    - Cross-disciplinary connection detection
    """

    def _get_system_prompt(self) -> str:
        return LITERATURE_READER_SYSTEM_PROMPT

    def __init__(
        self,
        agent_id: str = "lit_reader_001",
        agent_name: str = "Literature Reader Agent",
        config: Optional[Config] = None,
        logger: Optional[Logger] = None,
        literature_processor: Optional[LiteratureProcessor] = None,
        literature_store: Optional[LiteratureStore] = None,
        vector_store: Optional[VectorStore] = None,
        semantic_model: Optional[SemanticModel] = None,
        knowledge_graph: Optional[KnowledgeGraph] = None,
    ):
        super().__init__(
            agent_id=agent_id,
            agent_name=agent_name,
            agent_type=AgentType.LITERATURE_READER,
            config=config,
            logger=logger,
        )

        self._literature_processor = literature_processor or LiteratureProcessor(
            config=self.config, logger=self.logger
        )
        self._literature_store = literature_store
        self._vector_store = vector_store
        self._semantic_model = semantic_model
        self._knowledge_graph = knowledge_graph

        self._analysis_cache: Dict[str, LiteratureDeepAnalysis] = {}
        self._processed_literatures: List[str] = []

    def get_capabilities(self) -> List[str]:
        return [
            "deep_literature_comprehension",
            "research_question_identification",
            "hypothesis_extraction",
            "methodology_analysis",
            "results_analysis",
            "entity_extraction",
            "relation_extraction",
            "knowledge_graph_population",
            "cross_disciplinary_connection_detection",
            "novelty_assessment",
            "semantic_indexing",
            "paper_summarization",
        ]

    def execute(self, task: Optional[Dict[str, Any]] = None) -> AgentResponse:
        if task is None:
            return AgentResponse.from_error(
                "No task provided to LiteratureReaderAgent",
                agent_id=self.agent_id,
            )

        start_time = time.time()
        self._current_task = task

        try:
            task_type = task.get("task_type", "")

            self._update_progress("init", 0.1, f"Starting task: {task_type}")

            if task_type == "process_pdf":
                response = self._process_pdf_deep(task)
            elif task_type == "process_directory":
                response = self._process_directory_deep(task)
            elif task_type == "deep_analyze":
                response = self._deep_analyze(task)
            elif task_type == "extract_entities":
                response = self._extract_entities_llm(task)
            elif task_type == "extract_relations":
                response = self._extract_relations_llm(task)
            elif task_type == "search_literature":
                response = self._search_literature(task)
            elif task_type == "get_literature_info":
                response = self._get_literature_info(task)
            elif task_type == "extract_summaries":
                response = self._extract_summaries_llm(task)
            elif task_type == "build_knowledge_graph":
                response = self._build_knowledge_graph_from_literature(task)
            elif task_type == "find_cross_disciplinary_connections":
                response = self._find_cross_disciplinary_connections(task)
            else:
                response = AgentResponse.from_error(
                    f"Unknown task type: {task_type}",
                    agent_id=self.agent_id,
                )

            execution_time = time.time() - start_time
            self.record_execution(task, response, execution_time)

            self._update_progress("complete", 1.0, f"Task completed in {execution_time:.2f}s")

            return response

        except Exception as e:
            self._status = AgentStatus.ERROR
            error_msg = f"LiteratureReaderAgent execution failed: {e}"
            self.logger.error(error_msg)

            return AgentResponse.from_error(
                error_msg,
                agent_id=self.agent_id,
                task_type=task_type if task else None,
            )

    def _process_pdf_deep(self, task: Dict[str, Any]) -> AgentResponse:
        pdf_path = task.get("pdf_path")
        if not pdf_path:
            return AgentResponse.from_error(
                "pdf_path is required for process_pdf task",
                agent_id=self.agent_id,
            )

        self.logger.info(f"Deep processing PDF: {pdf_path}")
        self._update_progress("parsing", 0.2, "Parsing PDF...")

        try:
            result = self._literature_processor.process_pdf(pdf_path)

            self._update_progress("storing", 0.3, "Storing literature...")

            if self._literature_store:
                self._literature_store.add(result)

            literature_id = result.get("id")
            if literature_id:
                self._processed_literatures.append(literature_id)

            self._update_progress("indexing", 0.4, "Indexing vectors...")

            if self._vector_store:
                self._index_literature_vectors(result)

            full_text = ""
            text_chunks = result.get("text_chunks", [])
            for chunk in text_chunks:
                if hasattr(chunk, "text"):
                    full_text += chunk.text + "\n"
                elif isinstance(chunk, dict):
                    full_text += chunk.get("text", "") + "\n"

            self._update_progress("analyzing", 0.5, "Deep analyzing with LLM...")

            deep_analysis = None
            if full_text and self._llm:
                deep_analysis = self._perform_deep_analysis(
                    full_text,
                    literature_id=literature_id,
                    title=result.get("metadata", {}).get("title", "Unknown") if hasattr(result.get("metadata"), "get") else "Unknown",
                )

                if deep_analysis and literature_id:
                    self._analysis_cache[literature_id] = deep_analysis

                self._update_progress("graph", 0.8, "Building knowledge graph...")

                if self._knowledge_graph and deep_analysis:
                    self._populate_knowledge_graph(deep_analysis, literature_id)

            self._update_progress("complete", 1.0, "Processing complete")

            response_data = {
                "literature_id": literature_id,
                "title": result.get("metadata", {}).get("title", "Unknown") if hasattr(result.get("metadata"), "get") else "Unknown",
                "chunk_count": len(text_chunks),
                "section_count": len(result.get("sections", [])),
                "reference_count": len(result.get("references", [])),
                "deep_analysis": deep_analysis,
            }

            if deep_analysis:
                response_data.update({
                    "research_questions_count": len(deep_analysis.research_questions),
                    "hypotheses_count": len(deep_analysis.hypotheses),
                    "entities_count": len(deep_analysis.entities),
                    "relations_count": len(deep_analysis.relations),
                    "key_findings_count": len(deep_analysis.key_findings),
                })

            return AgentResponse.from_data(
                data=response_data,
                agent_id=self.agent_id,
                pdf_path=pdf_path,
            )

        except Exception as e:
            self.logger.error(f"PDF processing failed: {e}")
            return AgentResponse.from_error(
                f"Failed to process PDF: {e}",
                agent_id=self.agent_id,
                pdf_path=pdf_path,
            )

    def _process_directory_deep(self, task: Dict[str, Any]) -> AgentResponse:
        directory_path = task.get("directory_path")
        if not directory_path:
            return AgentResponse.from_error(
                "directory_path is required for process_directory task",
                agent_id=self.agent_id,
            )

        self.logger.info(f"Deep processing directory: {directory_path}")

        try:
            results = self._literature_processor.process_directory(directory_path)
            
            processed_count = 0
            failed_count = 0
            literature_ids = []

            total = len(results)
            for i, result in enumerate(results):
                progress = 0.1 + (i / total) * 0.8
                self._update_progress(
                    "processing",
                    progress,
                    f"Processing {i+1}/{total}: {result.get('metadata', {}).get('title', 'Unknown')}"
                )

                try:
                    if self._literature_store:
                        self._literature_store.add(result)

                    literature_id = result.get("id")
                    if literature_id:
                        literature_ids.append(literature_id)
                        self._processed_literatures.append(literature_id)

                    if self._vector_store:
                        self._index_literature_vectors(result)

                    processed_count += 1

                except Exception as e:
                    self.logger.warning(f"Failed to process literature: {e}")
                    failed_count += 1

            self._update_progress("complete", 1.0, "Directory processing complete")

            return AgentResponse.from_data(
                data={
                    "total_found": len(results),
                    "processed_count": processed_count,
                    "failed_count": failed_count,
                    "literature_ids": literature_ids,
                },
                agent_id=self.agent_id,
                directory_path=directory_path,
            )

        except Exception as e:
            return AgentResponse.from_error(
                f"Failed to process directory: {e}",
                agent_id=self.agent_id,
            )

    def _perform_deep_analysis(
        self,
        text: str,
        literature_id: str,
        title: str,
    ) -> Optional[LiteratureDeepAnalysis]:
        """Perform deep LLM analysis of the literature text."""
        
        if not self._llm:
            self.logger.warning("LLM not available for deep analysis")
            return None

        max_chars = 120000
        if len(text) > max_chars:
            text = text[:max_chars]
            self.logger.warning(f"Text truncated to {max_chars} chars for LLM analysis")

        try:
            self.logger.info(f"Performing deep LLM analysis for: {title}")

            system_prompt = """You are a scientific literature analysis expert. Analyze the provided academic paper text and extract structured information.

## Analysis Goals:
1. Identify all research questions and hypotheses
2. Analyze the methodology in detail
3. Extract key findings and results
4. Understand the discussion and conclusions
5. Identify key entities (concepts, methods, datasets, theories)
6. Extract relationships between entities
7. Assess novelty and cross-disciplinary potential

## Output Format:
Return a JSON object following this schema:
{
    "research_questions": [{"question_text": "...", "question_type": "...", "importance": "..."}],
    "hypotheses": [{"hypothesis_text": "...", "hypothesis_type": "...", "testable": true/false, "justification": "..."}],
    "methodology": {
        "overall_approach": "...",
        "research_design": "...",
        "key_techniques": ["..."],
        "data_collection": "...",
        "sample_description": "...",
        "analysis_methods": ["..."],
        "validity_assessment": "..."
    },
    "results": {
        "key_findings": ["..."],
        "quantitative_highlights": [{"metric": "...", "value": "...", "context": "..."}],
        "significant_results": ["..."],
        "effect_sizes": [{"measure": "...", "value": "...", "interpretation": "..."}],
        "unexpected_findings": ["..."]
    },
    "discussion": {
        "main_conclusions": ["..."],
        "interpretations": ["..."],
        "implications": ["..."],
        "limitations": ["..."],
        "future_research": ["..."],
        "connections_to_literature": ["..."]
    },
    "entities": {
        "concepts": ["..."],
        "methods": ["..."],
        "datasets": ["..."],
        "theories": ["..."],
        "technologies": ["..."],
        "domain_terms": ["..."]
    },
    "relations": {
        "causal_relations": [{"cause": "...", "effect": "...", "evidence": "..."}],
        "comparative_relations": [{"entity_a": "...", "entity_b": "...", "comparison": "..."}],
        "hierarchical_relations": [{"parent": "...", "child": "...", "relation": "..."}],
        "temporal_relations": [{"before": "...", "after": "...", "relation": "..."}],
        "associative_relations": [{"entity_a": "...", "entity_b": "...", "association": "..."}]
    },
    "research_domain": "...",
    "subfields": ["..."],
    "keywords": ["..."],
    "novelty_assessment": "...",
    "contribution_type": "...",
    "cross_disciplinary_potential": "..."
}

## Critical Instructions:
- Be thorough but concise
- Only include information explicitly stated or strongly implied in the text
- For quantitative_highlights, extract specific numbers, p-values, effect sizes
- For relations, be specific about what entities are related and how
- If information is not present, use empty lists or "Not specified"
- Ensure valid JSON format"""

            user_prompt = f"""Please analyze this academic paper titled: {title}

Paper Content:
{text}

Provide a complete structured analysis in JSON format."""

            prompt = self.create_prompt(system_prompt, user_prompt)
            
            response = self.invoke_llm(
                prompt,
                parse_json=True,
                title=title,
            )

            if not response.success:
                self.logger.warning(f"Deep analysis LLM call failed: {response.errors}")
                return None

            parsed_data = response.data
            if isinstance(parsed_data, str):
                try:
                    import json
                    parsed_data = json.loads(parsed_data)
                except json.JSONDecodeError:
                    self.logger.warning("Failed to parse LLM response as JSON")
                    return None

            analysis = self._convert_to_literature_analysis(
                parsed_data,
                literature_id=literature_id,
                title=title,
            )

            return analysis

        except Exception as e:
            self.logger.error(f"Deep analysis failed: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _convert_to_literature_analysis(
        self,
        data: Dict[str, Any],
        literature_id: str,
        title: str,
    ) -> LiteratureDeepAnalysis:
        """Convert parsed JSON data to LiteratureDeepAnalysis object."""
        
        analysis = LiteratureDeepAnalysis(
            literature_id=literature_id,
            title=title,
        )

        try:
            rqs = data.get("research_questions", [])
            for rq in rqs:
                if isinstance(rq, dict):
                    q_text = rq.get("question_text", "")
                    if q_text:
                        analysis.research_questions.append(q_text)

            hyps = data.get("hypotheses", [])
            for hyp in hyps:
                if isinstance(hyp, dict):
                    h_text = hyp.get("hypothesis_text", "")
                    if h_text:
                        analysis.hypotheses.append(h_text)

            methodology = data.get("methodology", {})
            if isinstance(methodology, dict):
                analysis.methodology_summary = methodology.get("overall_approach", "")
                analysis.methodology_type = methodology.get("research_design", "")
                analysis.key_methods = methodology.get("key_techniques", [])
                analysis.experimental_design = methodology.get("data_collection", "")
                analysis.sample_description = methodology.get("sample_description", "")

            results = data.get("results", {})
            if isinstance(results, dict):
                analysis.key_findings = results.get("key_findings", [])
                analysis.quantitative_results = results.get("quantitative_highlights", [])
                analysis.statistical_significance = [
                    {"result": r, "significant": True} 
                    for r in results.get("significant_results", [])
                ]

            discussion = data.get("discussion", {})
            if isinstance(discussion, dict):
                analysis.main_conclusions = discussion.get("main_conclusions", [])
                analysis.implications = discussion.get("implications", [])
                analysis.limitations = discussion.get("limitations", [])
                analysis.future_work = discussion.get("future_research", [])

            entities = data.get("entities", {})
            if isinstance(entities, dict):
                all_entities = []
                for entity_type, entity_list in entities.items():
                    if isinstance(entity_list, list):
                        for entity_text in entity_list:
                            all_entities.append(ExtractedEntity(
                                entity_id=Utils.generate_id("ent"),
                                entity_text=entity_text,
                                entity_type=entity_type,
                                confidence=0.8,
                            ))
                analysis.entities = all_entities

            relations = data.get("relations", {})
            if isinstance(relations, dict):
                all_relations = []
                
                causal = relations.get("causal_relations", [])
                for rel in causal:
                    if isinstance(rel, dict):
                        all_relations.append(ExtractedRelation(
                            source_entity=rel.get("cause", ""),
                            target_entity=rel.get("effect", ""),
                            relation_type="causes",
                            confidence=0.7,
                            context=rel.get("evidence", ""),
                        ))

                comparative = relations.get("comparative_relations", [])
                for rel in comparative:
                    if isinstance(rel, dict):
                        all_relations.append(ExtractedRelation(
                            source_entity=rel.get("entity_a", ""),
                            target_entity=rel.get("entity_b", ""),
                            relation_type="compared_with",
                            confidence=0.7,
                            context=rel.get("comparison", ""),
                        ))

                associative = relations.get("associative_relations", [])
                for rel in associative:
                    if isinstance(rel, dict):
                        all_relations.append(ExtractedRelation(
                            source_entity=rel.get("entity_a", ""),
                            target_entity=rel.get("entity_b", ""),
                            relation_type="associated_with",
                            confidence=0.6,
                            context=rel.get("association", ""),
                        ))

                analysis.relations = all_relations

            analysis.domain = data.get("research_domain")
            analysis.subfields = data.get("subfields", [])
            analysis.keywords = data.get("keywords", [])

            all_key_concepts = []
            if isinstance(entities, dict):
                for entity_list in entities.values():
                    if isinstance(entity_list, list):
                        all_key_concepts.extend(entity_list)
            analysis.key_concepts = list(set(all_key_concepts))[:50]

            cross_disc = data.get("cross_disciplinary_potential", "")
            if cross_disc and "Not specified" not in cross_disc:
                analysis.cross_disciplinary_connections = [cross_disc]

            novelty = data.get("novelty_assessment", "")
            contribution = data.get("contribution_type", "")
            if novelty or contribution:
                analysis.contributions.append(ResearchContribution(
                    contribution_type=contribution or "unknown",
                    description=novelty or "No novelty assessment available",
                    novelty_score=0.5,
                ))

            analysis.llm_confidence = 0.75
            analysis.analysis_quality = 0.7

        except Exception as e:
            self.logger.warning(f"Error converting analysis data: {e}")

        return analysis

    def _deep_analyze(self, task: Dict[str, Any]) -> AgentResponse:
        """Perform deep analysis on existing literature."""
        
        literature_id = task.get("literature_id")
        text = task.get("text", "")
        
        if not text and not literature_id:
            return AgentResponse.from_error(
                "Either 'text' or 'literature_id' must be provided for deep_analyze",
                agent_id=self.agent_id,
            )

        if not text and literature_id:
            if literature_id in self._analysis_cache:
                return AgentResponse.from_data(
                    data=self._analysis_cache[literature_id],
                    agent_id=self.agent_id,
                    from_cache=True,
                )

            if self._literature_store:
                literature = self._literature_store.get(literature_id)
                if literature:
                    text = literature.full_text if hasattr(literature, "full_text") else ""
                    if not text:
                        return AgentResponse.from_error(
                            f"Literature {literature_id} has no text content",
                            agent_id=self.agent_id,
                        )
                else:
                    return AgentResponse.from_error(
                        f"Literature not found: {literature_id}",
                        agent_id=self.agent_id,
                    )

        if not self._llm:
            return AgentResponse.from_error(
                "LLM not available for deep analysis",
                agent_id=self.agent_id,
            )

        title = task.get("title", f"Analysis_{literature_id or 'unknown'}")
        
        self._update_progress("analyzing", 0.3, "Performing deep LLM analysis...")
        
        analysis = self._perform_deep_analysis(
            text,
            literature_id=literature_id or Utils.generate_id("lit"),
            title=title,
        )

        if not analysis:
            return AgentResponse.from_error(
                "Deep analysis failed to produce results",
                agent_id=self.agent_id,
            )

        if literature_id:
            self._analysis_cache[literature_id] = analysis

        if self._knowledge_graph:
            self._update_progress("graph", 0.8, "Building knowledge graph...")
            self._populate_knowledge_graph(analysis, literature_id)

        self._update_progress("complete", 1.0, "Deep analysis complete")

        return AgentResponse.from_data(
            data=analysis,
            agent_id=self.agent_id,
            literature_id=literature_id,
        )

    def _extract_entities_llm(self, task: Dict[str, Any]) -> AgentResponse:
        """Extract entities using LLM."""
        
        text = task.get("text", "")
        entity_types = task.get("entity_types", ["concepts", "methods", "theories"])
        
        if not text:
            return AgentResponse.from_error(
                "No text provided for entity extraction",
                agent_id=self.agent_id,
            )

        if not self._llm:
            return AgentResponse.from_error(
                "LLM not available for entity extraction",
                agent_id=self.agent_id,
            )

        system_prompt = f"""You are an expert at extracting entities from scientific text.
Extract the following types of entities: {', '.join(entity_types)}.

For each entity, provide:
1. The entity text
2. The entity type (from the list above)
3. A brief context snippet

Return as JSON array:
[
    {{"entity": "entity_text", "type": "entity_type", "context": "context_snippet"}},
    ...
]"""

        user_prompt = f"""Extract entities from this text:

{text[:8000]}

Return only the JSON array."""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, parse_json=True)

        return response

    def _extract_relations_llm(self, task: Dict[str, Any]) -> AgentResponse:
        """Extract relations using LLM."""
        
        text = task.get("text", "")
        relation_types = task.get("relation_types", ["causal", "comparative", "associative"])
        
        if not text:
            return AgentResponse.from_error(
                "No text provided for relation extraction",
                agent_id=self.agent_id,
            )

        if not self._llm:
            return AgentResponse.from_error(
                "LLM not available for relation extraction",
                agent_id=self.agent_id,
            )

        system_prompt = f"""You are an expert at extracting relationships between entities from scientific text.
Focus on these relationship types: {', '.join(relation_types)}.

For each relationship, provide:
1. Source entity
2. Target entity  
3. Relationship type
4. Evidence snippet

Return as JSON array:
[
    {{"source": "entity_a", "target": "entity_b", "relation": "relation_type", "evidence": "context"}},
    ...
]"""

        user_prompt = f"""Extract relationships from this text:

{text[:8000]}

Return only the JSON array."""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, parse_json=True)

        return response

    def _extract_summaries_llm(self, task: Dict[str, Any]) -> AgentResponse:
        """Generate structured summaries using LLM."""
        
        text = task.get("text", "")
        summary_type = task.get("summary_type", "comprehensive")
        max_length = task.get("max_length", 1000)
        
        if not text:
            literature_id = task.get("literature_id")
            if literature_id and self._literature_store:
                literature = self._literature_store.get(literature_id)
                if literature:
                    text = literature.full_text[:50000] if hasattr(literature, "full_text") else ""

        if not text:
            return AgentResponse.from_error(
                "No text provided for summarization",
                agent_id=self.agent_id,
            )

        if not self._llm:
            return AgentResponse.from_error(
                "LLM not available for summarization",
                agent_id=self.agent_id,
            )

        if summary_type == "structured":
            system_prompt = """Create a structured scientific summary with these sections:
1. Research Objective
2. Key Methodology
3. Main Findings
4. Conclusions
5. Limitations

Be concise and scientific."""
        elif summary_type == "critical":
            system_prompt = """Create a critical summary that includes:
1. What the authors claim
2. What evidence they provide
3. Strengths of the work
4. Weaknesses/limitations
5. Your objective assessment

Be balanced and evidence-based."""
        else:
            system_prompt = f"""Create a comprehensive scientific summary of the paper.
Focus on: research questions, methodology, key findings, and implications.
Keep it under {max_length} words."""

        user_prompt = f"""Summarize this paper:

{text[:30000]}

Summary:"""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, max_length=str(max_length))

        return response

    def _populate_knowledge_graph(
        self,
        analysis: LiteratureDeepAnalysis,
        literature_id: str,
    ) -> None:
        """Populate knowledge graph from deep analysis results."""
        
        if self._knowledge_graph is None:
            return

        self.logger.info(f"Populating knowledge graph from literature: {literature_id}")

        source_metadata = {
            "literature_id": literature_id,
            "paper_title": analysis.title,
            "source": "literature_analysis",
        }

        for entity in analysis.entities:
            node_id = Utils.generate_id("node")
            
            existing = self._knowledge_graph.find_nodes_by_label(entity.entity_text)
            if existing:
                node_id = existing[0].node_id
            else:
                node = KnowledgeNode(
                    node_id=node_id,
                    label=entity.entity_text,
                    entity_type=entity.entity_type,
                    metadata={
                        **source_metadata,
                        "confidence": entity.confidence,
                        "context": entity.context,
                    },
                )
                self._knowledge_graph.add_node(node)

        for relation in analysis.relations:
            if not relation.source_entity or not relation.target_entity:
                continue

            source_nodes = self._knowledge_graph.find_nodes_by_label(relation.source_entity)
            target_nodes = self._knowledge_graph.find_nodes_by_label(relation.target_entity)

            if source_nodes and target_nodes:
                rel = KnowledgeRelation(
                    source_id=source_nodes[0].node_id,
                    target_id=target_nodes[0].node_id,
                    relation_type=relation.relation_type,
                    metadata={
                        **source_metadata,
                        "confidence": relation.confidence,
                        "context": relation.context,
                    },
                )
                try:
                    self._knowledge_graph.add_relation(rel)
                except Exception as e:
                    self.logger.debug(f"Failed to add relation: {e}")

        paper_node = KnowledgeNode(
            node_id=literature_id,
            label=analysis.title[:100],
            entity_type="paper",
            metadata={
                **source_metadata,
                "domain": analysis.domain,
                "keywords": analysis.keywords,
                "research_questions": analysis.research_questions[:5] if analysis.research_questions else [],
            },
        )
        self._knowledge_graph.add_node(paper_node)

        for concept in analysis.key_concepts[:20]:
            concept_nodes = self._knowledge_graph.find_nodes_by_label(concept)
            if concept_nodes:
                rel = KnowledgeRelation(
                    source_id=literature_id,
                    target_id=concept_nodes[0].node_id,
                    relation_type="discusses",
                    metadata=source_metadata,
                )
                try:
                    self._knowledge_graph.add_relation(rel)
                except:
                    pass

    def _build_knowledge_graph_from_literature(self, task: Dict[str, Any]) -> AgentResponse:
        """Build knowledge graph from processed literature."""
        
        literature_ids = task.get("literature_ids", [])
        
        if not literature_ids and self._analysis_cache:
            literature_ids = list(self._analysis_cache.keys())

        if not literature_ids:
            return AgentResponse.from_error(
                "No literature IDs provided for knowledge graph building",
                agent_id=self.agent_id,
            )

        if self._knowledge_graph is None:
            return AgentResponse.from_error(
                "Knowledge graph not available",
                agent_id=self.agent_id,
            )

        built_count = 0
        for lit_id in literature_ids:
            if lit_id in self._analysis_cache:
                self._populate_knowledge_graph(self._analysis_cache[lit_id], lit_id)
                built_count += 1

        return AgentResponse.from_data(
            data={
                "processed_count": built_count,
                "total_nodes": self._knowledge_graph.node_count,
                "total_relations": self._knowledge_graph.relation_count,
            },
            agent_id=self.agent_id,
        )

    def _find_cross_disciplinary_connections(self, task: Dict[str, Any]) -> AgentResponse:
        """Find potential cross-disciplinary connections using LLM."""
        
        if not self._knowledge_graph:
            return AgentResponse.from_error(
                "Knowledge graph not available for cross-disciplinary analysis",
                agent_id=self.agent_id,
            )

        if not self._llm:
            return AgentResponse.from_error(
                "LLM not available for cross-disciplinary analysis",
                agent_id=self.agent_id,
            )

        nodes = list(self._knowledge_graph.get_all_nodes())
        concepts = []
        for node in nodes[:100]:
            concepts.append({
                "label": node.label,
                "type": node.entity_type,
                "metadata": node.metadata,
            })

        system_prompt = """You are a cross-disciplinary research expert.
Analyze these concepts from academic papers and identify:
1. Concepts that could bridge different research domains
2. Potential interdisciplinary research questions
3. Unusual combinations that could lead to innovation

For each connection, provide:
- Source concept
- Target concept  
- Connection type
- Innovation potential score (0-1)
- Rationale

Return as JSON array."""

        user_prompt = f"""Analyze these concepts for cross-disciplinary connections:

{str(concepts)[:15000]}

Return JSON array of potential connections."""

        prompt = self.create_prompt(system_prompt, user_prompt)
        response = self.invoke_llm(prompt, parse_json=True)

        return response

    def _search_literature(self, task: Dict[str, Any]) -> AgentResponse:
        query = task.get("query", "")
        top_k = task.get("top_k", 10)
        filter_metadata = task.get("filter_metadata")
        search_type = task.get("search_type", "semantic")

        if search_type == "semantic" and self._vector_store:
            results = self._vector_store.search(
                query=query,
                top_k=top_k,
                filter_metadata=filter_metadata,
            )
            return AgentResponse.from_data(
                data={
                    "query": query,
                    "results": results,
                    "result_count": len(results),
                    "search_type": "semantic",
                },
                agent_id=self.agent_id,
            )
        elif self._literature_store:
            results = self._literature_store.search_by_keyword(query)
            return AgentResponse.from_data(
                data={
                    "query": query,
                    "results": results[:top_k],
                    "result_count": len(results[:top_k]),
                    "search_type": "keyword",
                },
                agent_id=self.agent_id,
            )
        else:
            return AgentResponse.from_error(
                "No vector store or literature store available for search",
                agent_id=self.agent_id,
            )

    def _get_literature_info(self, task: Dict[str, Any]) -> AgentResponse:
        literature_id = task.get("literature_id")

        if not self._literature_store:
            return AgentResponse.from_error(
                "Literature store not available",
                agent_id=self.agent_id,
            )

        if literature_id:
            literature = self._literature_store.get(literature_id)
            if literature:
                analysis = self._analysis_cache.get(literature_id)
                return AgentResponse.from_data(
                    data={
                        "literature": literature.to_dict() if hasattr(literature, "to_dict") else str(literature),
                        "deep_analysis": analysis,
                    },
                    agent_id=self.agent_id,
                )
            else:
                return AgentResponse.from_error(
                    f"Literature not found: {literature_id}",
                    agent_id=self.agent_id,
                )
        else:
            all_literatures = self._literature_store.get_all()
            return AgentResponse.from_data(
                data={
                    "total_count": len(all_literatures),
                    "literatures": [
                        {
                            "id": lit.id if hasattr(lit, "id") else str(lit),
                            "title": lit.title if hasattr(lit, "title") else "Unknown",
                            "has_deep_analysis": (
                                lit.id in self._analysis_cache 
                                if hasattr(lit, "id") else False
                            ),
                        }
                        for lit in all_literatures
                    ],
                    "statistics": self._literature_store.get_statistics(),
                    "analyzed_count": len(self._analysis_cache),
                },
                agent_id=self.agent_id,
            )

    def _index_literature_vectors(self, literature: Dict[str, Any]) -> None:
        if self._vector_store is None:
            return

        text_chunks = literature.get("text_chunks", [])
        literature_id = literature.get("id")

        texts = []
        metadatas = []
        chunk_indices = []

        for chunk in text_chunks:
            if hasattr(chunk, "text"):
                texts.append(chunk.text)
                metadatas.append(getattr(chunk, "metadata", {}))
                chunk_indices.append(getattr(chunk, "chunk_index", None))
            elif isinstance(chunk, dict):
                texts.append(chunk.get("text", ""))
                metadatas.append(chunk.get("metadata", {}))
                chunk_indices.append(chunk.get("chunk_index"))

        if texts:
            self._vector_store.add_batch(
                texts=texts,
                metadatas=metadatas,
                literature_ids=[literature_id] * len(texts),
                chunk_indices=chunk_indices,
            )

    @property
    def literature_store(self) -> Optional[LiteratureStore]:
        return self._literature_store

    @property
    def vector_store(self) -> Optional[VectorStore]:
        return self._vector_store

    @property
    def knowledge_graph(self) -> Optional[KnowledgeGraph]:
        return self._knowledge_graph

    @property
    def analyzed_count(self) -> int:
        return len(self._analysis_cache)

    @property
    def processed_count(self) -> int:
        return len(self._processed_literatures)

    def get_analysis(self, literature_id: str) -> Optional[LiteratureDeepAnalysis]:
        return self._analysis_cache.get(literature_id)

    def get_all_analyses(self) -> Dict[str, LiteratureDeepAnalysis]:
        return self._analysis_cache.copy()

    def clear_cache(self) -> None:
        self._analysis_cache.clear()
        self.logger.info("Analysis cache cleared")
