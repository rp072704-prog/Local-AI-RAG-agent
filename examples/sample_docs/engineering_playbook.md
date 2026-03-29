# Engineering Playbook

When the knowledge base changes, the agent should reindex the updated file instead of duplicating vectors.

The indexing pipeline therefore:

1. loads the document
2. chunks the text
3. deletes old vectors for that source
4. inserts the new chunks

This behavior keeps retrieval stable and prevents stale answers from lingering in the index.

