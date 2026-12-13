from app.rag import RAG

rag = RAG()

while True:
    '''
    question = input("\nమీ ప్రశ్న (exit to quit): ")

    if question.lower() == "exit":
        break
    '''
    question = "దొంగ దొంగతనం చేయడానికి ఎవరి ఇంటికి వెళ్ళాడు?"
    result = rag.ask(question)

    print("\nసమాధానం:")
    print(result["answer"])

    print("\nRetrieved chunks:")
    for source in result["sources"]:
        print(
            f"- {source['source']} "
            f"(chunk {source['chunk_id']}, "
            f"score: {source['score']:.3f})"
        )
