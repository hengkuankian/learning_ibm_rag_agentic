import chromadb
from chromadb.utils import embedding_functions
from data import BOOKS

def perform_advanced_search(collection, all_items):

    # Example 1: Similarity search for "magical fantasy adventure"
    print("\n1. Searching for Python developers:")
    query_text = "magical fantasy adventure"
    results = collection.query(
        query_texts=[query_text],
        n_results=3
    )
    print(f"Query: '{query_text}'")
    for i, (doc_id, document, distance) in enumerate(zip(
        results['ids'][0], results['documents'][0], results['distances'][0]
    )):
        metadata = results['metadatas'][0][i]
        print(f"  {i+1}. {metadata['id']} ({doc_id}) - Distance: {distance:.4f}")
        print(f"     title: {metadata['title']}, author: {metadata['author']}")
        print(f"     Document: {document[:100]}...")

    # Example 2: Filter books by genre (Fantasy or Science Fiction)
    print("\n3. Finding all books with genre Fantasy and Science fiction:")
    results = collection.get(
        where={"genre": "Fantasy"}
    )
    print(f"Found {len(results['ids'])} books with genre Fantasy and Science fiction:")
    for i, doc_id in enumerate(results['ids']):
        metadata = results['metadatas'][i]
        print(f"  - {metadata['title']}: {metadata['author']} ({metadata['genre']})")

    # Example 3: Filter books by rating (4.0 or higher)
    print("\n4. Finding books with rating (4.0 or higher):")
    results = collection.get(
        where={"rating": {"$gte": 4.0}}
    )
    print(f"Found {len(results['ids'])} highly rated books:")
    for i, doc_id in enumerate(results['ids']):
        metadata = results['metadatas'][i]
        print(f"  - {metadata['title']}: {metadata['author']} ({metadata['genre']})")

    print("\n=== Combined Search: Similarity + Metadata Filtering ===")
    # Example 4: Find highly-rated dystopian books
    print("\n6. Finding highly-rated dystopian books:")
    query_text = "dystopian related books"
    results = collection.query(
        query_texts=[query_text],
        n_results=5,
        where={"rating": {"$gte": 4.0}}
    )

    print(f"Query: '{query_text}'")
    for i, (doc_id, document, distance) in enumerate(zip(
        results['ids'][0], results['documents'][0], results['distances'][0]
    )):
        metadata = results['metadatas'][0][i]
        print(f"  {i+1}. {metadata['id']} ({doc_id}) - Distance: {distance:.4f}")
        print(f"     title: {metadata['title']}, author: {metadata['author']}")
        print(f"     rating: {metadata['rating']}")
        print(f"     Document: {document[:100]}...")

    # Example 5: Books published in a specific decade
    decade_s = 1950
    decade_e = 1970

    results = collection.get(
        where={
            "$and": [
                {"year": {"$gte": decade_s}},
                {"year": {"$lte": decade_e}}
            ]
        }
    )
    print(f"Found {len(results['ids'])} published in a decade between {decade_s} and {decade_e}:")
    for i, doc_id in enumerate(results['ids']):
        metadata = results['metadatas'][i]
        print(f"     title: {metadata['title']}, author: {metadata['author']}")
        print(f"     rating: {metadata['rating']}, year: {metadata['year']}")

if __name__ == '__main__':
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    client = chromadb.Client()
    collection_name = "books_collection"

    try:
        collection = client.create_collection(
            # Specifying the name of the collection to be created
            name=collection_name,
            # Adding metadata to describe the collection
            metadata={"description": "A collection for storing books data"},
            # Configuring the collection with cosine distance and embedding function
            configuration={
                "hnsw": {"space": "cosine"},
                "embedding_function": ef
            }
        )

        books = BOOKS
       
        book_documents = []
        for book in books:
            document = f"The book titled '{book['title']}' by {book['author']} is a {book['genre']} novel published in {book['year']}. "
            document += f"It tells {book['description']}. "
            document += f"The story is set in {book['setting']} and explores themes such as {book['themes']}. "
            document += f"It has a reader rating of {book['rating']} and spans {book['pages']} pages."
            book_documents.append(document)

      
        collection.add(
            ids=[book["id"] for book in books],
            documents=book_documents,
            metadatas=[{
                "id": book["id"],
                "title": book["title"],
                "author": book["author"],
                "genre": book["genre"],
                "year": book["year"],
                "rating": book["rating"],
                "pages": book["pages"],
                "description": book["description"],
                "themes": book["themes"],
                "setting": book["setting"],
            } for book in books]
        )

        print(f"Collection created: {collection.name}")



    except Exception as error:
        # Catching and handling any errors that occur within the 'try' block
        # Logs the error message to the console for debugging purposes
        print(f"Error: {error}")


    all_items = collection.get()
    print("Collection contents:")
    print(f"Number of documents: {len(all_items['documents'])}")

    perform_advanced_search(collection, all_items)