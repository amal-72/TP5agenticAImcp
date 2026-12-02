# TP5 - Agentic AI, LangChain, LangGraph et MCP

Ce projet explore la conception d'applications intelligentes reposant sur les agents IA, les workflows automatisés, le RAG et l'intégration d'outils externes.

## Présentation du projet

Le travail est organisé en quatre parties complémentaires :

- Développement d'agents avec LangChain
- Construction de workflows avec LangGraph
- Communication entre agents et outils avec le Model Context Protocol (MCP)
- Réalisation d'une solution multi-agents dédiée au service après-vente (Smart SAV AI)

## Environnement technique

- Python et uv
- LangChain et LangGraph
- Ollama : Llama 3.2:3b et Qwen3:4b selon les modules
- Nomic Embed Text
- ChromaDB et FAISS
- Model Context Protocol (MCP)
- n8n
- Streamlit
- CLIP et PyTorch
- Transformers
- Git et GitHub

## Partie 1 - Agents avec LangChain

Le notebook `agentic_ai_with_langchain_V3.ipynb` présente plusieurs fonctionnalités :

- Création et utilisation d'agents
- Gestion de l'historique des conversations
- Intégration d'outils personnalisés
- Recherche avec DuckDuckGo et Tavily
- Exécution de code Python avec PythonREPL
- Utilisation de middlewares
- Mise en place de garde-fous
- Validation humaine avec Human in the Loop
- Mise en œuvre du RAG agentique

## Partie 2 - Workflows avec LangGraph

Le notebook `demo_langgraph.ipynb` aborde la modélisation de workflows intelligents :

- Définition de graphes et de leurs composants
- Gestion des transitions conditionnelles
- Création de boucles et de processus décisionnels
- Agents capables d'utiliser des outils
- Streaming des réponses
- Conservation de l'état et de la mémoire
- Recherche documentaire avec Agentic RAG
- Architecture multi-agents
- Utilisation de LangGraph Studio
- Développement d'interfaces avec Streamlit

## Partie 3 - Model Context Protocol (MCP)

Le répertoire `mcp_demo/` présente une architecture client-serveur permettant à un agent IA d'accéder à des outils externes.

Il comprend :

- Un serveur MCP accessible en HTTP
- Un client connecté à LangChain
- Une intégration avec n8n
- Deux outils exposés : addition et multiplication

Exemple de résultat :

15 × 8 = 120

## Partie 4 - Smart SAV AI : système multi-agents multimodal

Le répertoire `sav/` contient une application intelligente dédiée au service après-vente.

La solution repose sur un orchestrateur qui analyse la demande et la dirige vers l'agent approprié.

### Agent documentaire

- Recherche dans une documentation technique à l'aide du RAG
- Exploitation des informations textuelles et des références d'images
- Génération de réponses à partir des documents récupérés
- Utilisation de Nomic Embed Text pour la vectorisation
- Utilisation de Llama 3.2:3b via Ollama pour la génération

### Agent garantie

- Consultation d'un registre local des garanties
- Recherche à partir du numéro de série
- Vérification de la date d'expiration de la garantie

### Architecture et interface

- Exposition des fonctionnalités documentaires via un serveur MCP
- Communication entre l'orchestrateur et les outils MCP
- Routage des demandes selon leur catégorie
- Interface utilisateur développée avec Streamlit
- Affichage des réponses, des sources documentaires et des références d'images

## Structure du projet

```text
TP5agenticAImcp/
│
├── mcp_demo/
│   ├── client.py
│   ├── server.py
│   └── n8n_workflow.json
│
├── sav/
│   ├── data/
│   │   ├── images/
│   │   ├── garanties.json
│   │   └── manuels.json
│   ├── agents.py
│   ├── app_sav.py
│   ├── garantie.py
│   ├── mcp_server.py
│   ├── orchestrateur.py
│   ├── rag_multimodal.py
│   └── vision.py
│
├── studio/
│   ├── agent.py
│   └── rag_agent.py
│
├── agentic_ai_with_langchain_V3.ipynb
├── demo_langgraph.ipynb
├── app.py
├── main.py
├── langgraph.json
├── pyproject.toml
├── uv.lock
└── README.md
