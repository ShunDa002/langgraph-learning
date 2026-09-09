from langchain_community.document_loaders import WikipediaLoader


def main():
    name = "Tesla"
    question = "Who is founder?"
    loader = WikipediaLoader(query=name, load_max_docs=1)
    loaded_data = loader.load()[0].page_content
    print(loaded_data)


if __name__ == "__main__":
    main()
