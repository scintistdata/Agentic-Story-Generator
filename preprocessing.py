
import json
from LLMHelper import llm
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException


def process_story(raw_file_path, processed_file_path=None):

    # Load the raw JSON file
    with open(raw_file_path, "r", encoding="utf-8") as file:
        storys = json.load(file)

    enriched_storys = []

    for i, story in enumerate(storys):

        # Extract metadata from the current story
        metadata = extract_metadata(story['Story'])

        story_with_metadata = story | metadata
        enriched_storys.append(story_with_metadata)

        # Print extracted metadata
        # print(f"\nStory {i + 1}")
        # print("Language:", metadata["language"])
        # print("Line count:", metadata["line_count"])
        # print("Tags:", metadata["tags"])

    unified_tags = get_unified_tags(enriched_storys)
    tag_mapping = unified_tags["tag_mapping"]
    for post in enriched_storys:
        current_tags = post['tags']
        new_tags = { tag_mapping.get(tag, tag) for tag in current_tags }
        post['tags'] = list(new_tags)

    # with open(processed_file_path, encoding='utf-8', mode="w") as outfile:
    #     json.dump(enriched_storys, outfile, indent=4)



    # Save enriched stories
    if processed_file_path:
        with open(processed_file_path, "w", encoding="utf-8") as outfile:
            json.dump(enriched_storys, outfile, indent=4, ensure_ascii=False)

    return enriched_storys


def extract_metadata(story):

    template = '''
    You are given a story. Extract the number of lines,
    language of the post and tags.

    1. Return valid JSON. No preamble.
    2. JSON object should have exactly three keys:
       line_count, language and tags.
    3. tags is an array of text tags. Extract maximum two tags.
    4. Language should be English, Italian and Urdu.

    Here is the actual story:

    {story}
    '''

    pt = PromptTemplate.from_template(template)
    chain = pt | llm

    # Pass the actual story
    response = chain.invoke({"story": story})

    try:
        json_parser = JsonOutputParser()
        res = json_parser.parse(response.content)

    except OutputParserException:
        raise OutputParserException("Unable to parse story metadata.")

    return res

def get_unified_tags(posts_with_metadata):
    unique_tags = set()
    # Loop through each post and extract the tags
    for post in posts_with_metadata:
        unique_tags.update(post['tags'])  # Add the tags to the set

    # unique_tags_list = ','.join(unique_tags)
    unique_tags_list = sorted(unique_tags)
    template = '''
    
    You are an expert in tag normalization, semantic classification, and entity resolution.

Your task is to analyze the tags associated with a collection of stories and unify tags that have the same or very similar meanings into consistent canonical tags.

### Instructions

1. **Identify equivalent tags:** Merge tags that are spelling variations, capitalization differences, singular/plural variations, abbreviations, or genuine synonyms.
   - Example: `Sci-Fi`, `sci fi`, and `Science Fiction` → `Science Fiction`.
   - Example: `moral`, `Moral Lesson`, and `morality` → `Moral`.

2. **Preserve distinct entities:** Do not merge specific book titles, character names, authors, or other named entities into generic genres or themes.
   - Example: `Frankenstein` must remain `Frankenstein`, even if it is associated with `Science Fiction`.
   - Example: `Romeo and Juliet` must remain `Romeo and Juliet`, even if it is associated with `Tragedy`.

3. **Use broader categories carefully:** You may associate a specific tag with a broader category when appropriate, but do not replace the original specific entity.
   - Example: `Detective` can be associated with `Mystery`, but should not automatically be treated as an identical tag.

4. **Standardize formatting:** Use consistent title case, spelling, and terminology for all canonical tags.

5. **Preserve meaning:** Do not merge tags simply because they appear in the same story or belong to related topics. Merge only when their meanings are equivalent or sufficiently similar.

6. **Avoid unnecessary categories:** Do not create new tags unless they are needed to represent a meaningful category.

### Output requirements

Return valid JSON only, using this structure:

- `tag_mapping` must contain every unique original tag and its normalized equivalent.
- `unified_tags` must contain all unique canonical tags, with duplicates removed.
- Do not include explanations, Markdown formatting, or text outside the JSON.

### Input tags

{tags}

    
    '''

    pt = PromptTemplate.from_template(template)
    chain = pt | llm
    # response = chain.invoke(input={"tags": str(unique_tags_list)})
    response = chain.invoke(input={"tags": json.dumps(unique_tags_list)})
    try:
        json_parser = JsonOutputParser()
        res = json_parser.parse(response.content)
    except OutputParserException:
        raise OutputParserException("Context too big. Unable to parse jobs.")
    return res



if __name__ == "__main__":
    process_story(
        "data/raw_storys.json",
        "data/processed_storys.json"
    )
