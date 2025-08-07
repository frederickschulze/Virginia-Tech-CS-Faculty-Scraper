import ScraperFunctions as sf
import pandas as pd
import datetime
import os

prompt_before_query = False  # toggle OpenAI prompt preview
print_output = True  # toggle printing during run

# optionally set range of professors to process
testDF_startIndex = 0  # inclusive
testDF_endIndex = None  # inclusive; use None to run to end

def main():
    prof_list = sf.get_professor_cards()
    if print_output:
        print(f"Prof list: {prof_list}")
    
    df = pd.DataFrame(prof_list)
    df["Research Topics"] = ""
    df["Research Summary"] = ""
    df["AI Relevance (1-5)"] = ""
    df["Location (Info Page)"] = ""
    df["Location (Web Search)"] = ""
    
    if print_output:
        print(df)

    # slice dataframe to test range
    if testDF_endIndex is not None:
        testDF = df.iloc[testDF_startIndex : testDF_endIndex + 1]
    else:
        testDF = df.iloc[testDF_startIndex:]

    # iterate over just the test subset
    for profIndex, row in testDF.iterrows():
        url = row["Profile_url"]
        name = row["Name"]
        if print_output:
            print(f"\nProcessing index {profIndex}: {name} | {url}")

        prof_soup = sf.find_prof_info(url, printInfo=False)

        # handle network error case
        if isinstance(prof_soup, str) and prof_soup in ["HTTP Error", "Request Exception"]:
            df.loc[profIndex, "Research Topics"] = prof_soup
            df.loc[profIndex, "Research Summary"] = prof_soup
            df.loc[profIndex, "Location (Info Page)"] = prof_soup

            # still try to do location via web search
            try:
                location_web = sf.extract_location_websearch(name, prompt_before_query)
                if print_output:
                    print(f"GPT Location (Web Search): {location_web}")
                df.loc[profIndex, "Location (Web Search)"] = location_web
            except Exception as e:
                if print_output:
                    print(f"Error in extract_location_websearch: {e}")
                df.loc[profIndex, "Location (Web Search)"] = f"Exception: {e}"
            continue

        # clean formatting from HTML
        prof_html = sf.clean_html(str(prof_soup))

        # research topics column
        try:
            prof_researchtopics = sf.extract_research_topics(prof_html, url, prompt_before_query)
            if print_output:
                print(f"GPT Research Topics: {prof_researchtopics}")
            df.loc[profIndex, "Research Topics"] = prof_researchtopics
        except Exception as e:
            df.loc[profIndex, "Research Topics"] = f"Exception: {e}"

        # research summary column
        try:
            prof_researchsummary = sf.extract_research_summary(prof_html, url, prompt_before_query)
            if print_output:
                print(f"GPT Research Summary: {prof_researchsummary}")
            df.loc[profIndex, "Research Summary"] = prof_researchsummary
        except Exception as e:
            if print_output:
                print(f"Error in extract_research_summary: {e}")
            df.loc[profIndex, "Research Summary"] = f"Exception: {e}"

        # AI relevance column
        try:
            ai_score = sf.extract_ai_relevance(prof_html, url, prompt_before_query)
            if print_output:
                print(f"GPT AI Relevance: {ai_score}")
            df.loc[profIndex, "AI Relevance (1-5)"] = ai_score
        except Exception as e:
            if print_output:
                print(f"Error in extract_ai_relevance: {e}")
            df.loc[profIndex, "AI Relevance (1-5)"] = f"Exception: {e}"

        # location from info page column
        try:
            location_info = sf.extract_location_infopage(prof_html, url, prompt_before_query)
            if print_output:
                print(f"GPT Location (Info Page): {location_info}")
            df.loc[profIndex, "Location (Info Page)"] = location_info
        except Exception as e:
            if print_output:
                print(f"Error in extract_location_infopage: {e}")
            df.loc[profIndex, "Location (Info Page)"] = f"Exception: {e}"

        # location from web search column
        try:
            location_web = sf.extract_location_websearch(name, prompt_before_query)
            if print_output:
                print(f"GPT Location (Web Search): {location_web}")
            df.loc[profIndex, "Location (Web Search)"] = location_web
        except Exception as e:
            if print_output:
                print(f"Error in extract_location_websearch: {e}")
            df.loc[profIndex, "Location (Web Search)"] = f"Exception: {e}"

    if print_output:
        print("Final df:")
        print(df)

    # auto-create results folder and filename
    timestamp = datetime.datetime.now().strftime("%m-%d_%H-%M")
    start = testDF_startIndex
    end = testDF_endIndex if testDF_endIndex is not None else "end"
    filename = f"professor_results_{start}-{end}_{timestamp}.csv"

    os.makedirs("results", exist_ok=True)
    df.to_csv(os.path.join("results", filename), index=True)
    if print_output:
        print(f"Saved to: results/{filename}")


if __name__ == "__main__":
    main()