"""
RAG Pipeline Implementation with Google Gemini AI
Complete Retrieval-Augmented Generation system for Bank of Maharashtra Loan Assistant

Uses FREE Google Gemini API instead of OpenAI
"""

import os
import re
import numpy as np
from typing import List, Tuple, Dict
import logging
import json
from pathlib import Path

# AI/ML Imports
from sentence_transformers import SentenceTransformer
import faiss
import google.generativeai as genai
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

class RAGPipeline:
    """
    Complete RAG (Retrieval-Augmented Generation) Pipeline with Google Gemini
    
    Loads Markdown content from a directory of JSON files, chunks the text,
    builds a FAISS index, and uses Google Gemini for answer generation.
    """
    def __init__(self, knowledge_base_dir: str, chunk_size: int = 500):
        logger.info("Initializing RAG Pipeline with Google Gemini...")
        
        self.chunk_size = chunk_size
        self.chunks = []
        self.embeddings = None
        self.faiss_index = None
        
        self.full_knowledge_base = self._load_knowledge_base_from_json_dir(knowledge_base_dir)
        logger.info(f"Loaded combined knowledge base: {len(self.full_knowledge_base)} characters")
        
        # Get Gemini API key
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables. "
                           "Get your free API key from https://makersuite.google.com/app/apikey")
        
        # Initialize Gemini
        try:
            genai.configure(api_key=api_key)
            self.gemini_model = genai.GenerativeModel('gemini-2.5-flash')
            logger.info("✅ Google Gemini initialized!")
        except Exception as e:
            logger.error(f"Failed to initialize Gemini: {e}")
            raise
        
        logger.info("Loading embedding model (this may take a moment)...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        logger.info("✅ Embedding model loaded!")
        logger.info("✅ RAG Pipeline initialized!")
    
    def _load_knowledge_base_from_json_dir(self, directory_path: str) -> str:
        knowledge_texts = []
        base_dir = Path(directory_path)
        
        if not base_dir.is_dir():
            raise FileNotFoundError(f"Knowledge base directory not found: {directory_path}")
        
        json_files = list(base_dir.glob('*.json'))
        if not json_files:
            raise FileNotFoundError(f"No JSON files found in directory: {directory_path}")
        
        logger.info(f"Found {len(json_files)} JSON files. Combining content...")
        
        for file_path in json_files:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    content = data.get('scraped_content', data.get('content', '')).strip()
                    product_name = data.get('loan_type', data.get('product_name', file_path.stem))
                    
                    if content:
                        # Add document separator for chunking and context
                        knowledge_texts.append(f"\n\n--- DOCUMENT START: {product_name} ---\n\n{content}")
                    else:
                        logger.warning(f"File {file_path.name} is missing 'content' or 'scraped_content' field.")
            except Exception as e:
                logger.error(f"Error reading or parsing {file_path.name}: {e}")
        
        if not knowledge_texts:
            raise ValueError("No content found in any JSON files. Check your JSON structure.")
        
        return "\n".join(knowledge_texts)
    
    def create_chunks(self, overlap: int = 100) -> int:
        logger.info("Creating text chunks...")
        
        paragraphs = self.full_knowledge_base.split('\n\n')
        current_chunk = ""
        
        for paragraph in paragraphs:
            if not paragraph.strip():
                continue
            if len(current_chunk) + len(paragraph) > self.chunk_size and current_chunk:
                self.chunks.append(current_chunk.strip())
                if '--- DOCUMENT START:' in current_chunk[-overlap:]:
                    current_chunk = paragraph
                else:
                    current_chunk = current_chunk[-overlap:] + "\n\n" + paragraph
            else:
                current_chunk += "\n\n" + paragraph if current_chunk else paragraph
        
        if current_chunk:
            self.chunks.append(current_chunk.strip())
        
        logger.info(f"✅ Created {len(self.chunks)} chunks")
        # Stats
        if self.chunks:
            chunk_sizes = [len(c) for c in self.chunks]
            logger.info(f"  Chunk size stats: Average {np.mean(chunk_sizes):.0f}, Min {np.min(chunk_sizes)}, Max {np.max(chunk_sizes)} chars")
        return len(self.chunks)
    
    def generate_embeddings(self) -> bool:
        logger.info("Generating embeddings for all chunks...")
        try:
            if not self.chunks:
                raise ValueError("No chunks created. Call create_chunks() first.")
            
            self.embeddings = self.embedding_model.encode(
                self.chunks,
                convert_to_numpy=True,
                show_progress_bar=True
            )
            logger.info(f"✅ Embeddings generated!")
            logger.info(f"  Shape: {self.embeddings.shape}")
            logger.info(f"  Total vectors: {len(self.embeddings)}")
            logger.info(f"  Dimensions per vector: {self.embeddings.shape[1]}")
            return True
        except Exception as e:
            logger.error(f"Error generating embeddings: {str(e)}")
            raise
    
    def build_faiss_index(self) -> bool:
        logger.info("Building FAISS index...")
        try:
            if self.embeddings is None:
                raise ValueError("Embeddings not generated yet. Call generate_embeddings() first.")
            
            embedding_dimension = self.embeddings.shape[1]
            self.faiss_index = faiss.IndexFlatL2(embedding_dimension)
            self.faiss_index.add(self.embeddings.astype(np.float32))
            logger.info(f"✅ FAISS index built! Vectors: {self.faiss_index.ntotal}")
            
            faiss.write_index(self.faiss_index, 'loan_faiss_index.index')
            logger.info("  Index saved to 'loan_faiss_index.index'")
            return True
        except Exception as e:
            logger.error(f"Error building FAISS index: {str(e)}")
            raise
    
    def retrieve_relevant_chunks(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        try:
            if self.faiss_index is None:
                raise ValueError("FAISS index not built yet.")
            query_embedding = self.embedding_model.encode(query, convert_to_numpy=True)
            query_embedding = np.array([query_embedding]).astype(np.float32)
            distances, indices = self.faiss_index.search(query_embedding, top_k)
            results = []
            for idx, distance in zip(indices[0], distances[0]):
                similarity = 1 / (1 + distance)
                chunk = self.chunks[idx]
                results.append((chunk, similarity))
            return results
        except Exception as e:
            logger.error(f"Error retrieving chunks: {str(e)}")
            return []
    
    def generate_answer(self, query: str, context_chunks: List[str]) -> str:
        """Generate answer using Google Gemini"""
        try:
            context = "\n\n".join(context_chunks)
            
            # Create prompt for Gemini
            prompt = f"""You are a helpful Bank of Maharashtra loan assistant.

Your role is to answer questions about Bank of Maharashtra's loan products based ONLY on the provided information below.

DO NOT use external knowledge. If the information is not in the provided context, say "I don't have that information in my knowledge base."

Be accurate, helpful, and concise. Format numerical or list data using markdown for clarity.

Context Information:
{context}

User Question: {query}

Please provide a helpful and accurate answer based only on the above context:"""
            
            # Generate response using Gemini
            response = self.gemini_model.generate_content(prompt)
            answer = response.text
            
            return answer
            
        except Exception as e:
            logger.error(f"Error generating answer with Gemini: {str(e)}")
            # Fallback to simple extraction
            return self._simple_extraction(query, context_chunks)
    
    def _simple_extraction(self, query: str, context_chunks: List[str]) -> str:
        """Fallback: Simple text extraction if Gemini fails"""
        combined = "\n".join(context_chunks)
        query_lower = query.lower()
        
        # Extract relevant information based on keywords
        if any(word in query_lower for word in ['interest', 'rate', '%', 'percentage']):
            lines = [l for l in combined.split('\n') if any(w in l.lower() for w in ['interest', 'rate', '%', 'p.a', 'per annum'])]
            if lines:
                return "**Interest Rate Information:**\n\n" + "\n".join(lines[:5])
        
        if any(word in query_lower for word in ['document', 'documents', 'required', 'need']):
            lines = [l for l in combined.split('\n') if any(w in l.lower() for w in ['document', 'proof', 'certificate', 'pan', 'aadhar'])]
            if lines:
                return "**Required Documents:**\n\n" + "\n".join(lines[:8])
        
        if any(word in query_lower for word in ['eligib', 'qualify', 'criteria']):
            lines = [l for l in combined.split('\n') if any(w in l.lower() for w in ['eligib', 'age', 'income', 'salary'])]
            if lines:
                return "**Eligibility Criteria:**\n\n" + "\n".join(lines[:8])
        
        # Default: return first 500 characters
        return combined[:500] + "...\n\n*For more information, please contact Bank of Maharashtra.*"
    
    def answer_question(self, query: str, top_k: int = 5) -> Dict:
        logger.info(f"\n{'='*70}")
        logger.info(f"Processing Query: {query}")
        logger.info(f"{'='*70}")
        try:
            logger.info("Step 1: Retrieving relevant chunks...")
            retrieved_chunks = self.retrieve_relevant_chunks(query, top_k)
            if not retrieved_chunks:
                logger.warning("No relevant chunks found!")
                return {
                    'query': query,
                    'answer': 'Sorry, I could not find information relevant to your query in the knowledge base.',
                    'sources': [],
                    'average_confidence': 0.0
                }
            logger.info(f"Retrieved {len(retrieved_chunks)} relevant chunks:")
            for i, (chunk, score) in enumerate(retrieved_chunks, 1):
                source_hint = "Unknown Source"
                match = re.search(r'--- DOCUMENT START: (.*) ---', chunk)
                if match:
                    source_hint = match.group(1).strip()
                logger.info(f"\n  Chunk {i} (Relevance: {score:.3f}, Source: {source_hint}):")
                logger.info(f"  {chunk[:150].replace(chr(10), ' ')}...")
            context_chunks = [chunk for chunk, _ in retrieved_chunks]
            logger.info("\nStep 2: Generating answer with Google Gemini...")
            answer = self.generate_answer(query, context_chunks)
            avg_confidence = np.mean([score for _, score in retrieved_chunks])
            logger.info(f"\n✅ Answer generated! Average Confidence Score: {avg_confidence:.3f}")
            
            result = {
                'query': query,
                'answer': answer,
                'sources': [
                    {
                        'text': chunk[:150].replace('\n', ' ') + '...',
                        'confidence': score
                    }
                    for chunk, score in retrieved_chunks
                ],
                'average_confidence': avg_confidence
            }
            return result
        except Exception as e:
            logger.error(f"Error in answer_question: {str(e)}")
            return {
                'query': query,
                'answer': f'An error occurred: {str(e)}',
                'sources': [],
                'average_confidence': 0.0
            }
    
    def interactive_chat(self):
        print("\n" + "="*70)
        print("🏦 BANK OF MAHARASHTRA LOAN PRODUCT ASSISTANT")
        print("Powered by Google Gemini AI")
        print("="*70)
        print("\nWelcome! I can answer questions about Bank of Maharashtra's loan products.")
        print("Type 'exit' or 'quit' to end the conversation.\n")
        
        while True:
            try:
                query = input("\n💬 Your Question: ").strip()
                if query.lower() in ['exit', 'quit', 'bye', 'thanks', 'goodbye']:
                    print("\n👋 Thank you for using Bank of Maharashtra Loan Assistant!")
                    print("Have a great day! 😊\n")
                    break
                if not query:
                    print("Please enter a valid question.")
                    continue
                result = self.answer_question(query)
                print("\n" + "-"*70)
                print("🤖 Assistant:")
                print("-"*70)
                print(result['answer'])
                print(f"\n📊 Confidence Score: {result['average_confidence']:.1%}")
                if result['sources']:
                    print("\n📚 Information Sources Used (Snippet):")
                    for i, source in enumerate(result['sources'], 1):
                        print(f"\n{i}. {source['text']}")
                        print(f"   (Relevance: {source['confidence']:.1%})")
            except KeyboardInterrupt:
                print("\n\n⚠️ Chat interrupted by user.")
                break
            except Exception as e:
                logger.error(f"Error in chat: {str(e)}")
                print(f"❌ An error occurred: {str(e)}")

def main():
    """Main entry point for RAG pipeline"""
    try:
        logger.info("="*70)
        logger.info("BANK OF MAHARASHTRA RAG PIPELINE WITH GOOGLE GEMINI")
        logger.info("="*70)
        
        # Updated to match your actual directory
        KNOWLEDGE_BASE_DIR = r'D:\BACKUP\Navneet\Projects\rag_pipeline\bank_of_maharashtra_rag\bom_loan_knowledge_base'
        
        logger.info("\n1. Initializing RAG Pipeline...")
        rag = RAGPipeline(KNOWLEDGE_BASE_DIR, chunk_size=500)
        
        logger.info("\n2. Creating text chunks...")
        rag.create_chunks()
        
        logger.info("\n3. Generating embeddings...")
        rag.generate_embeddings()
        
        logger.info("\n4. Building FAISS index...")
        rag.build_faiss_index()
        
        logger.info("\n5. Testing with sample queries...")
        print("\n" + "="*70)
        print("TESTING RAG PIPELINE WITH SAMPLE QUERIES")
        print("="*70)
        test_queries = [
            "What are the documents required for a car loan?",
            "Can you tell me about the eligibility criteria for the Maha Super Flexi Housing Loan Scheme?",
            "What interest rates apply to a personal loan?"
        ]
        for query in test_queries:
            result = rag.answer_question(query)
            print(f"\n{'='*70}")
            print(f"Query: {query}")
            print(f"Answer: {result['answer'][:200]}...")
            print(f"Confidence: {result['average_confidence']:.1%}")
        
        logger.info("\n6. Starting interactive chat mode...")
        rag.interactive_chat()
        
    except FileNotFoundError as e:
        logger.error(f"File/Directory not found: {str(e)}")
        logger.info(f"Please ensure the directory exists with JSON files.")
        logger.info("Run the data scraping script first to populate the knowledge base.")
    except ValueError as e:
        logger.error(f"Configuration error: {str(e)}")
        logger.info("Please get your FREE Gemini API key from https://makersuite.google.com/app/apikey")
        logger.info("Then add it to your .env file: GEMINI_API_KEY=your_key_here")
    except Exception as e:
        logger.error(f"Fatal error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # To use this script, ensure you have the following packages installed:
    # pip install sentence-transformers faiss-cpu google-generativeai python-dotenv numpy
    main()
