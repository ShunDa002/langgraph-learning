from src.agents.agents import build_search_agent, build_reader_agent, writer_chain, critic_chain

def run_research_pipeline(topic: str) -> dict:
    state = {}

    # Step 1 - Search agent
    search_agent = build_search_agent()
    search_result = search_agent.invoke({
        "messages": [("user", f"Find recent, reliable and detailed information about: {topic}")]
    })

    state["search_result"] = search_result["messages"][-1].content

    print("Search result ", state["search_result"])


    # Step 2 - Reader agent
    print("\n" + "="*50)

    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke({
        "messages": [("user", 
            f"Based on the following search results about '{topic}', "
            f"pick the most relevant URL and scrape it for deeper content.\n\n"
            f"Search Results:\n{state['search_result'][:800]}"
        )]
    })

    state["scraped_content"] = reader_result["messages"][-1].content

    print("\nScraped Content: \n", state["scraped_content"])

    # Step 3 - Writer chain
    print("\n" + "="*50)

    research_combined = (
        f"SEARCH RESULTS: \n {state['search_result']}\n\n"
        f"DETAILED SCRAPED CONTENT: \n {state['scraped_content']}"
    )

    state["report"] = writer_chain.invoke({
        "topic": topic,
        "research": research_combined
    })

    print("\n Final Report \n", state["report"])

    # Step 4 - Critic chain
    print("\n" + "="*50)

    state["feedback"] = critic_chain.invoke({
        "report": state["report"]
    })

    print("\n Critic Report \n", state["feedback"])