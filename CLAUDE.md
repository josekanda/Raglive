# RAG LIVE — Support Client Plomberie

## Contexte
Projet RAG pour une entreprise de plomberie. L'objectif est d'assister les agents du support client (ou les clients directement) en répondant automatiquement aux questions courantes liées aux services de plomberie.

## Cas d'usage typiques
- Diagnostic de pannes courantes (fuite, canalisation bouchée, chauffe-eau, etc.)
- Informations sur les interventions proposées et leurs tarifs
- Prise de rendez-vous et disponibilités
- Suivi d'une intervention en cours
- Conseils d'entretien préventif
- FAQ (garanties, zones d'intervention, délais, urgences)

## Sources de données
<!-- À compléter -->
- Documentation technique des interventions
- Catalogue des services et tarifs
- FAQ existante
- Historique de tickets de support résolus
- Guides d'entretien et fiches produits

## Stack technique
<!-- À compléter -->
- LLM : (ex. Claude, GPT-4)
- Framework RAG : (ex. LangChain, LlamaIndex)
- Vector store : (ex. Chroma, Pinecone, pgvector)
- Interface : (ex. chatbot web, widget sur site client, API)
- Déploiement : (ex. cloud, on-premise)

## Structure du projet
<!-- À compléter au fur et à mesure -->

## Commandes utiles
<!-- À compléter -->

## Contraintes & Notes
- Langage des réponses : français
- Ton : professionnel mais accessible (clients non-techniques)
- Ne jamais inventer un tarif ou une disponibilité — toujours se baser sur les documents fournis
- Escalader vers un humain si la question dépasse la base de connaissances
