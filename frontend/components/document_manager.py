"""
DocuMind — Document Manager Component
=======================================
Sidebar component for uploading, listing, and deleting documents.
Communicates with the FastAPI backend via HTTP.
"""

from __future__ import annotations

import html
import requests
import streamlit as st
from typing import Optional

# Backend API URL
BACKEND_URL = "http://localhost:8000"


def _get_backend_url() -> str:
    """Get the backend URL (configurable via env)."""
    import os
    return os.environ.get("BACKEND_URL", BACKEND_URL)


def render_document_uploader():
    """Render the document upload widget in the sidebar."""
    st.caption("Upload PDF, DOCX, TXT, or Markdown files to build your knowledge base.")

    uploaded_file = st.file_uploader(
        "Choose a file",
        type=["pdf", "docx", "txt", "md"],
        key="doc_uploader",
        label_visibility="collapsed",
        help="Supported: PDF, DOCX, TXT, Markdown (max 50MB)",
    )

    if uploaded_file is not None:
        if st.button(
            "Upload & process",
            key="upload_btn",
            type="primary",
            icon=":material/upload:",
            width="stretch",
        ):
            _upload_document(uploaded_file)


def _upload_document(uploaded_file):
    """Upload a document to the backend API."""
    backend_url = _get_backend_url()

    with st.spinner("📤 Uploading and processing..."):
        try:
            files = {
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type or "application/octet-stream",
                )
            }
            response = requests.post(
                f"{backend_url}/api/documents/upload",
                files=files,
                timeout=120,
            )

            if response.status_code == 201:
                data = response.json()
                st.success(
                    f"✅ **{data['filename']}** processed!\n\n"
                    f"📄 {data.get('page_count', 0)} pages · "
                    f"🧩 {data.get('chunk_count', 0)} chunks"
                )
                # Clear the file uploader
                st.rerun()
            else:
                error = response.json().get("detail", "Upload failed")
                st.error(f"❌ {error}")

        except requests.ConnectionError:
            st.error(
                "❌ **Cannot connect to backend.**\n\n"
                "Make sure the FastAPI server is running:\n"
                "```\nuvicorn app.main:app --reload\n```"
            )
        except Exception as e:
            st.error(f"❌ Upload failed: {e}")


def render_document_list():
    """Render the list of uploaded documents."""
    backend_url = _get_backend_url()

    try:
        response = requests.get(f"{backend_url}/api/documents", timeout=10)
        if response.status_code != 200:
            return
    except requests.ConnectionError:
        st.markdown(
            '<p style="color: #5e5e76; font-size: 0.8rem; font-style: italic;">'
            'Backend not connected</p>',
            unsafe_allow_html=True,
        )
        return
    except Exception:
        return

    data = response.json()
    documents = data.get("documents", [])

    if not documents:
        st.caption("No documents uploaded yet.")
        return

    st.caption(f"{len(documents)} document{'s' if len(documents) != 1 else ''}")

    for doc in documents:
        _render_document_card(doc)


def _render_document_card(doc: dict):
    """Render a single document card with truncation and delete option."""
    # Status styling
    status = doc.get("status", "unknown")
    if status == "ready":
        status_html = '<span class="status-badge status-ready">● Ready</span>'
    elif status == "processing":
        status_html = '<span class="status-badge status-processing">◌ Processing</span>'
    elif status == "error":
        status_html = '<span class="status-badge status-error">✗ Error</span>'
    else:
        status_html = f'<span class="status-badge">{html.escape(str(status))}</span>'

    # File size formatting
    size_bytes = doc.get("file_size", 0)
    if size_bytes >= 1_048_576:
        size_str = f"{size_bytes / 1_048_576:.1f} MB"
    elif size_bytes >= 1024:
        size_str = f"{size_bytes / 1024:.0f} KB"
    else:
        size_str = f"{size_bytes} B"

    filename = doc.get("filename", "Unknown")
    safe_filename = html.escape(filename)
    file_ext = (doc.get("file_type") or "").lstrip(".").upper() or "FILE"
    chunks = doc.get("chunk_count", 0)
    pages = doc.get("page_count", 0)

    st.markdown(
        f"""
        <div class="doc-card">
            <div class="doc-card-header">
                <span class="doc-filename" title="{safe_filename}">{safe_filename}</span>
                {status_html}
            </div>
            <div class="doc-meta">
                {file_ext} · {size_str} · {pages} pages · {chunks} chunks
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.button(
            "Remove",
            key=f"del_{doc['id']}",
            icon=":material/delete:",
            help=f"Delete {filename}",
        ):
            _delete_document(doc["id"], filename)


def _delete_document(doc_id: str, filename: str):
    """Delete a document via the backend API."""
    backend_url = _get_backend_url()

    try:
        response = requests.delete(
            f"{backend_url}/api/documents/{doc_id}",
            timeout=10,
        )
        if response.status_code == 200:
            st.success(f"🗑️ Deleted **{filename}**")
            st.rerun()
        else:
            st.error("❌ Failed to delete document.")
    except Exception as e:
        st.error(f"❌ Delete failed: {e}")
