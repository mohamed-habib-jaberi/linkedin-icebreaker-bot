"""Module for extracting LinkedIn profile data."""

import time
import requests
import logging
from typing import Dict, Optional, Any

import config

logger = logging.getLogger(__name__)

def extract_linkedin_profile(
    linkedin_profile_url: str, 
    api_key: Optional[str] = None, 
    mock: bool = False
) -> Dict[str, Any]:
    """Extract LinkedIn profile data using ProxyCurl API or loads a premade JSON file.
    
    Args:
        linkedin_profile_url: The LinkedIn profile URL to extract data from.
        api_key: API key. If it is empty, the mock data is used.
        mock: If True, loads mock data from a premade JSON file instead of using the API.
    
    Returns:
        Dictionary containing the LinkedIn profile data.
    """
    start_time = time.time()
    
    try:
        # Choose the profile data source:
        # 1. mock=True or an empty API key loads the course sample
        # 2. Otherwise, use the API example below
        if mock or not api_key:
            logger.info("Using mock data from a premade JSON file...")
            mock_url = config.MOCK_DATA_URL
            # Download the sample JSON with:
            # 1. mock_url: The course profile data URL
            # 2. timeout: A 30-second request timeout
            response = requests.get(mock_url, timeout=30)
        else:
            logger.info("Starting to extract the LinkedIn profile...")

            # Proxycurl has shut down; this is the lab API example.
            # Replace the provider to fetch real profiles.
            # Configure the API request with:
            # 1. api_endpoint: The profile extraction endpoint
            # 2. Authorization: The API key sent as a Bearer token
            api_endpoint = "https://nubela.co/proxycurl/api/v2/linkedin"
            headers = {
                "Authorization": f"Bearer {api_key}"
            }

            # Specify the requested profile data:
            # 1. url and cache settings identify the profile and caching policy
            # 2. include options request skills, salary, and contact fields
            params = {
                "url": linkedin_profile_url,
                "fallback_to_cache": "on-error",
                "use_cache": "if-present",
                "skills": "include",
                "inferred_salary": "include",
                "personal_email": "include",
                "personal_contact_number": "include"
            }

            logger.info(f"Sending API request to ProxyCurl at {time.time() - start_time:.2f} seconds...")

            # Send an HTTP GET request with:
            # 1. headers and params: Authentication and query parameters
            # 2. timeout: A 10-second request timeout
            response = requests.get(api_endpoint, headers=headers, params=params, timeout=10)
        
        logger.info(f"Received response at {time.time() - start_time:.2f} seconds...")

        # Check if response is successful
        if response.status_code == 200:
            try:
                # Parse the JSON response
                data = response.json()
                
                # Clean the profile dictionary by:
                # 1. Removing empty lists, empty strings, and None values
                # 2. Excluding people_also_viewed and certifications, as in the lab
                data = {
                    k: v
                    for k, v in data.items()
                    if v not in ([], "", None) and k not in ["people_also_viewed", "certifications"]
                }

                # Remove profile picture URLs from groups to clean the data
                if data.get("groups"):
                    for group_dict in data.get("groups"):
                        group_dict.pop("profile_pic_url", None)

                return data
            except ValueError as e:
                logger.error(f"Error parsing JSON response: {e}")
                logger.error(f"Response content: {response.text[:200]}...")  # Print first 200 chars
                return {}
        else:
            logger.error(f"Failed to retrieve data. Status code: {response.status_code}")
            logger.error(f"Response: {response.text}")
            return {}
            
    except Exception as e:
        logger.error(f"Error in extract_linkedin_profile: {e}")
        return {}
